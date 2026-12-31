"""Metric projection of the resolved scene through the storyboarder's camera.

Every primitive is projected as the box SceneForge placed and sized, characters as their body box. Nothing
is added to the scene: an entity without a position or a size is left out and named in the notes. Screen
coordinates are fractions of the frame with the origin at the top-left corner and may fall outside 0-1 for a
box that reaches past the frame edge.
"""

import json
import math
from collections import namedtuple
from copy import deepcopy

from .camera import DEFAULT_ASPECT, FPS, SUPPORTED_MODES, Camera, CameraError, CameraShot, Keyframe, SubjectKeyframe
from .display_names import EntityRegistry, entity_id, scene_records
from .packet import SCENE_SCHEMA, eye_above_base

# Optical calibration applies only to the final projection, not camera placement.
FOV_TANGENT_SCALE = 1.15
BARREL_DISTORTION = 0.03
PERSPECTIVE_FOV_RANGE = (30.0, 110.0)
PERSPECTIVE_DEFAULT = round((55.0 - PERSPECTIVE_FOV_RANGE[0])
                            / (PERSPECTIVE_FOV_RANGE[1] - PERSPECTIVE_FOV_RANGE[0]) * 100, 2)

ProjectionProfile = namedtuple("ProjectionProfile", ("fov_limit_deg", "fov_tangent_scale", "barrel_distortion"))


def projection_profile(perspective):
    """Optical calibration for a 0-100 perspective slider value."""
    ratio = max(0.0, min(1.0, float(perspective) / 100.0))
    low, high = PERSPECTIVE_FOV_RANGE
    return ProjectionProfile(low + (high - low) * ratio,
                             1.0 + (FOV_TANGENT_SCALE - 1.0) * ratio,
                             BARREL_DISTORTION * ratio)

NEAR_CLIP = 0.05
REGION_SPLIT = (1 / 3, 2 / 3)
DEPTH_BANDS = (2.5, 6.0)
REGION_ORDER = ("left", "centre", "right")
BAND_ORDER = ("foreground", "midground", "background")
SAMPLE_ROWS = (0.1, 0.3, 0.5, 0.7, 0.9)
SAMPLE_COLUMNS = (-0.9, 0.0, 0.9)
WORLD_UP = (0.0, 1.0, 0.0)
EPSILON = 1e-9
HIT_EPSILON = 1e-4

# Head and face layout, shared by the camera checks and the graybox mannequin.
HEAD_BASE = 0.84
HEAD_HEIGHT = 0.14
HEAD_WIDTH = 0.32
HEAD_DEPTH = 0.42
FACE_EYE_SIZE = (0.075, 0.018, 0.02)
FACE_NOSE_SIZE = (0.060, 0.035, 0.12)
FACE_MOUTH_SIZE = (0.100, 0.012, 0.02)

# Smart camera placement. Offsets are fractions of the shot's authored camera distance.
FACE_CHECK_VIEWS = ("frontal", "three_quarter", "profile")
VIEW_ANGLE_RANGES = {"frontal": (0.0, 60.0), "three_quarter": (15.0, 75.0),
                     "profile": (60.0, 120.0), "back": (120.0, 180.0)}
DISTANCE_SCALES = tuple(round(1.0 - 0.05 * step, 2) for step in range(1, 16))
SEARCH_DISTANCES = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.25)
LATERAL_STEPS = (0.03, 0.06, 0.10, 0.15, 0.22, 0.30, 0.40, 0.50)
HEIGHT_STEPS = (0.02, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.50)
SEARCH_LATERALS = (0.0, 0.03, 0.10, 0.22, 0.40)
FOV_LIMITS = (5.0, 120.0)
LEGACY_PROJECTION = ProjectionProfile(FOV_LIMITS[1], FOV_TANGENT_SCALE, BARREL_DISTORTION)
SAMPLE_LIMIT = 12
# Pairs of the eight box corners that differ in one axis, i.e. the box edges.
EDGES = tuple((first, second) for first in range(8) for second in range(first + 1, 8)
              if bin(first ^ second).count("1") == 1)


class ProjectionError(ValueError):
    """A camera or scene value makes the projection undefined."""


# --- vectors ---------------------------------------------------------------------------------------------------------

def _add(first, second):
    return (first[0] + second[0], first[1] + second[1], first[2] + second[2])


def _sub(first, second):
    return (first[0] - second[0], first[1] - second[1], first[2] - second[2])


def _scale(vector, factor):
    return (vector[0] * factor, vector[1] * factor, vector[2] * factor)


def _dot(first, second):
    return first[0] * second[0] + first[1] * second[1] + first[2] * second[2]


def _cross(first, second):
    return (first[1] * second[2] - first[2] * second[1],
            first[2] * second[0] - first[0] * second[2],
            first[0] * second[1] - first[1] * second[0])


def _length(vector):
    return math.sqrt(_dot(vector, vector))


# --- camera ----------------------------------------------------------------------------------------------------------

class CameraPose:
    __slots__ = ("position", "target", "fov_y_deg", "forward", "right", "up", "tan_half", "distortion")

    def __init__(self, position, target, fov_y_deg, calibrated=True, tangent_scale=None, distortion=None):
        self.position = position
        self.target = target
        self.fov_y_deg = fov_y_deg
        forward = _sub(target, position)
        distance = _length(forward)
        if distance < 1e-6:
            raise ProjectionError(f"camera position {_metres(position)} and look_at are the same point")
        self.forward = _scale(forward, 1 / distance)
        # right = forward x up and up = right x forward keep the frame right handed (right x up = -forward),
        # so the camera's right is the frame's right and the world's +x is not mirrored against the map.
        right = _cross(self.forward, WORLD_UP)
        right_length = _length(right)
        if right_length < 1e-6:
            raise ProjectionError("camera looks straight up or down, so the frame has no defined rotation")
        self.right = _scale(right, 1 / right_length)
        self.up = _cross(self.right, self.forward)
        if tangent_scale is None:
            tangent_scale = FOV_TANGENT_SCALE if calibrated else 1.0
        if distortion is None:
            distortion = BARREL_DISTORTION if calibrated else 0.0
        self.tan_half = math.tan(math.radians(fov_y_deg) / 2) * tangent_scale
        self.distortion = distortion


def pose_from_frame(frame):
    """The projection pose of a frame, using the optical calibration that produced it."""
    projection = frame.get("projection") or {}
    return CameraPose(frame["position"], frame["target"], frame["fov_y_deg"],
                      tangent_scale=projection.get("fov_tangent_scale"),
                      distortion=projection.get("barrel_distortion"))


def _to_camera(pose, point):
    offset = _sub(point, pose.position)
    return (_dot(offset, pose.right), _dot(offset, pose.up), _dot(offset, pose.forward))


def _screen(pose, view, aspect):
    """Frame fractions of a camera-space point, origin top-left."""
    x = view[0] / (view[2] * pose.tan_half * aspect)
    y = view[1] / (view[2] * pose.tan_half)
    radius = math.hypot(x, y)
    if pose.distortion > 0 and radius > EPSILON:
        k = pose.distortion
        # Inverse of r_source = r_output * (1 + k * r_output**2).
        mapped = 2 / math.sqrt(3 * k) * math.sinh(math.asinh(1.5 * math.sqrt(3 * k) * radius) / 3)
        x *= mapped / radius
        y *= mapped / radius
    return (0.5 + x / 2, 0.5 - y / 2)


def project_point(pose, point, aspect):
    """(x, y, depth) of a world point in frame fractions, or None behind the camera."""
    view = _to_camera(pose, point)
    if view[2] <= NEAR_CLIP:
        return None
    x, y = _screen(pose, view, aspect)
    return x, y, view[2]


# --- scene -----------------------------------------------------------------------------------------------------------

class Entity:
    __slots__ = ("key", "name", "label", "kind", "primitive", "picture", "present", "center", "half", "right",
                 "forward", "up", "eye_height", "description", "occlusion_geometry", "subject_type", "orientation_deg", "pitch_deg", "roll_deg")

    def __init__(self, key, name, kind, primitive, picture, present, center, half, right, forward, eye_height, description="", occlusion_geometry=None):
        self.key = key
        self.name = name
        self.label = name
        self.kind = kind
        self.primitive = primitive
        self.picture = picture
        self.present = present
        self.center = center
        self.half = half
        self.right = right
        self.forward = forward
        self.up = (0.0, 1.0, 0.0)
        self.orientation_deg = math.degrees(math.atan2(forward[0], forward[2]))
        self.pitch_deg = self.roll_deg = 0.0
        self.eye_height = eye_height
        self.description = description
        self.occlusion_geometry = occlusion_geometry
        self.subject_type = "HUMAN" if kind == "character" else None

    @property
    def is_character(self):
        return self.kind == "character"

    @property
    def is_human(self):
        return self.is_character and self.subject_type == "HUMAN"

    @property
    def is_rigid(self):
        return self.is_character and self.subject_type == "OBJECT"


def _dict(value):
    return value if isinstance(value, dict) else {}


def _items(value):
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _occlusion_geometry(item, kind, label, notes):
    """Opaque shape of an entity: explicit occlusion_geometry or the documented default.

    Placement bounds always stay the entity's position, size and relations. Only the
    visibility geometry changes: SOLID is the whole bound, OPEN is nothing, and
    COMPONENTS is the list of primitives. Walls, character mannequins and non-physical
    markers keep their established behaviour; older objects without the field are solid.
    """
    raw = item.get("occlusion_geometry")
    mode = raw.get("mode") if isinstance(raw, dict) else None
    if isinstance(mode, str):
        mode = mode.strip().lower()
    if mode in ("custom", "compound", "parts"):
        mode = "components"
    explicit = mode in ("solid", "open", "components")
    if raw is not None and not explicit:
        notes.append(f"{label}: unrecognised occlusion geometry; the placement bounds are treated as solid.")
    if kind in ("opening", "placeholder"):
        return {"mode": "open"}
    if kind == "character":
        return {"mode": "solid"}
    if explicit:
        if mode == "components":
            components = raw.get("components")
            return {"mode": "components", "components": components if isinstance(components, list) else []}
        return {"mode": mode}
    # Packets saved before OCCLUSION TYPE: an ordinary object fills its bounds. A door
    # that declares itself open keeps the old transparent behaviour.
    if kind == "object" and item.get("type") == "door" and item.get("state") == "open":
        return {"mode": "open"}
    return {"mode": "solid"}


def _entity(item, kind, notes):
    name = item.get("name") if isinstance(item.get("name"), str) and item.get("name") else ""
    if kind == "character":
        key = item.get("char_id") or item.get("object_id")
    else:
        key = item.get("id")
    if not key:
        notes.append(f"a {kind} has no id; not projected.")
        return None
    label = name or str(key)
    position = _dict(item.get("position"))
    size = _dict(item.get("size"))
    x, y, z = (_number(position.get(axis)) for axis in "xyz")
    width, height, depth = (_number(size.get(axis)) for axis in "xyz")
    if None in (x, y, z):
        notes.append(f"{label}: position is missing or incomplete; not projected.")
        return None
    if None in (width, height, depth) or min(width, height, depth) <= 0:
        notes.append(f"{label}: size is missing or not positive; not projected.")
        return None
    orientation = _number(item.get("orientation_deg"))
    if orientation is None:
        notes.append(f"{label}: orientation_deg is missing; 0 degrees is used.")
        orientation = 0.0
    yaw = math.radians(orientation)
    right = (math.cos(yaw), 0.0, -math.sin(yaw))
    forward = (math.sin(yaw), 0.0, math.cos(yaw))
    picture = item.get("picture") if isinstance(item.get("picture"), str) else ""
    present = item.get("present_in_take") is not False
    eye_height = height
    if kind == "character" and item.get("subject_type", "HUMAN") == "HUMAN":
        if not picture:
            notes.append(f"{label}: no picture binding.")
        eye_height = _number(item.get("eye_height_m"))
        if eye_height is None or eye_height <= 0:
            eye_height = _number(item.get("height_m"))
            if eye_height is None or eye_height <= 0:
                eye_height = height
            notes.append(f"{label}: eye_height_m is missing; the eye line is taken at {eye_height:g} m.")
        # One rule for every posture: the eye line is counted from the base of the body box.
        fitted = eye_above_base(dict(item, eye_height_m=eye_height))
        if fitted is not None and abs(fitted - eye_height) > 1e-6:
            notes.append(f"{label}: eye line {eye_height:g} m does not fit the body box "
                         f"(base {y:g} m, height {height:g} m); {fitted:g} m above the base is used.")
            eye_height = fitted
    primitive = item.get("primitive_type") if isinstance(item.get("primitive_type"), str) else "box"
    if kind == "character" and item.get("subject_type", "HUMAN") == "HUMAN":
        primitive = "mannequin"
    elif kind not in ("placeholder", "wall") and primitive not in ("box", "cylinder", "sphere"):
        notes.append(f"{label}: primitive_type '{primitive}' is measured as a bounding box; its solid shape is that box.")
    center_y = y if kind == "placeholder" else y + height / 2
    if kind == "placeholder":
        base, top = _number(item.get("base_y")), _number(item.get("top_y"))
        if base is not None and top is not None:
            if top <= base:
                notes.append(f"{label}: invalid base_y/top_y; not projected.")
                return None
            center_y, height = (base + top) / 2, top - base
            if abs(center_y - y) > 1e-6 or abs(height - size["y"]) > 1e-6:
                notes.append(f"{label}: base_y/top_y disagree with position.y/size.y; vertical bounds are used.")
    description = item.get("description") if isinstance(item.get("description"), str) else ""
    geometry = _occlusion_geometry(item, kind, label, notes)
    entity = Entity(str(key), name or str(key), kind, primitive, picture, present,
                    (x, center_y, z), (width / 2, height / 2, depth / 2), right, forward, eye_height, description, geometry)
    if kind == "character":
        entity.subject_type = item.get("subject_type", "HUMAN")
        if entity.is_rigid:
            pitch, roll = float(item.get("pitch_deg", 0)), float(item.get("roll_deg", 0))
            cy, sy = math.cos(yaw), math.sin(yaw)
            cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
            cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
            entity.right = (cy*cr-sy*sp*sr, cp*sr, -sy*cr-cy*sp*sr)
            entity.up = (-cy*sr-sy*sp*cr, cp*cr, sy*sr-cy*sp*cr)
            entity.forward = (sy*cp, sp, cy*cp)
            entity.orientation_deg, entity.pitch_deg, entity.roll_deg = orientation, pitch, roll
    return entity


def scene_entities(scene, notes, registry=None):
    """Projected entities with the canonical label of the scene registry.

    ``Entity.key`` stays the immutable source ID and ``Entity.name`` keeps the authored text.
    ``Entity.label`` is the readable unique name from one registry built from the complete scene,
    so filtering, shot changes and moving entities cannot rename anything.
    """
    if registry is None:
        registry = EntityRegistry.from_scene(scene)
    entities = []
    occurrences = {}
    for kind, item in scene_records(scene):
        key = entity_id(kind, item)
        occurrence = 0 if key is None else occurrences.get(key, 0)
        if key is not None:
            occurrences[key] = occurrence + 1
        entity = _entity(item, kind, notes)
        if entity is None:
            continue
        if key is not None:
            entity.label = registry.label_for(key, occurrence)
        entities.append(entity)
    return entities


# --- face layout -----------------------------------------------------------------------------------------------------

def head_layout(entity):
    """Head and eye line of a character in metres: base, head box height, eye height, eye half spacing."""
    base_y = entity.center[1] - entity.half[1]
    width = entity.half[0] * 2
    height = entity.half[1] * 2
    depth = entity.half[2] * 2
    head_base = base_y + HEAD_BASE * height
    head_height = HEAD_HEIGHT * height
    eye_y = base_y + entity.eye_height
    eye_y = min(max(eye_y, head_base + 0.15 * head_height), head_base + 0.90 * head_height)
    return {"base_y": base_y, "width": width, "height": height, "depth": depth,
            "head_base": head_base, "head_height": head_height,
            "eye_y": eye_y, "eye_x": 0.10 * width}


def _face_point(entity, local_x, world_y, local_z):
    return (entity.center[0] + entity.right[0] * local_x + entity.forward[0] * local_z,
            world_y,
            entity.center[2] + entity.right[2] * local_x + entity.forward[2] * local_z)


def face_parts(entity):
    """Eye, nose and mouth boxes in character-local space: (kind, x, y above base, z, size in metres)."""
    layout = head_layout(entity)
    width, height, depth = layout["width"], layout["height"], layout["depth"]
    front = HEAD_DEPTH / 2 * depth
    eye_local_y = layout["eye_y"] - layout["base_y"]
    eye_size = (FACE_EYE_SIZE[0] * width, FACE_EYE_SIZE[1] * height, FACE_EYE_SIZE[2] * depth)
    nose_size = (FACE_NOSE_SIZE[0] * width, FACE_NOSE_SIZE[1] * height, FACE_NOSE_SIZE[2] * depth)
    mouth_size = (FACE_MOUTH_SIZE[0] * width, FACE_MOUTH_SIZE[1] * height, FACE_MOUTH_SIZE[2] * depth)
    nose_y = eye_local_y - 0.22 * layout["head_height"]
    mouth_y = eye_local_y - 0.45 * layout["head_height"]
    return [
        ("eye", layout["eye_x"], eye_local_y, front + 0.01 * depth, eye_size),
        ("eye", -layout["eye_x"], eye_local_y, front + 0.01 * depth, eye_size),
        ("nose", 0.0, nose_y, front + 0.04 * depth, nose_size),
        ("mouth", 0.0, mouth_y, front + 0.01 * depth, mouth_size),
    ]


def face_landmarks(entity):
    """World points of both eyes, the nose tip and the mouth centre on the character's face."""
    base_y = entity.center[1] - entity.half[1]
    points = {}
    for kind, x, y, z, size in face_parts(entity):
        if kind == "eye":
            name = "left_eye" if x > 0 else "right_eye"
            points[name] = _face_point(entity, x, base_y + y, z)
        elif kind == "nose":
            points["nose"] = _face_point(entity, x, base_y + y, z + size[2] / 2)
        else:
            points["mouth"] = _face_point(entity, x, base_y + y, z)
    return points


# --- boxes -----------------------------------------------------------------------------------------------------------

def _corners(entity):
    if entity.is_rigid:
        return [tuple(entity.center[i] + entity.right[i]*sx*entity.half[0] + entity.up[i]*sy*entity.half[1] + entity.forward[i]*sz*entity.half[2] for i in range(3))
                for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    center_x, center_y, center_z = entity.center
    half_x, half_y, half_z = entity.half
    right = entity.right
    forward = entity.forward
    return [
        (center_x + right[0] * sign_x * half_x + forward[0] * sign_z * half_z,
         center_y + sign_y * half_y,
         center_z + right[2] * sign_x * half_x + forward[2] * sign_z * half_z)
        for sign_x in (-1, 1)
        for sign_y in (-1, 1)
        for sign_z in (-1, 1)
    ]


def _box_screen(pose, entity, aspect):
    """(bbox, nearest depth) of a box on screen, clipped at the near plane, or None if wholly behind."""
    views = [_to_camera(pose, point) for point in _corners(entity)]
    points = []
    depths = []
    for first, second in EDGES:
        first_view, second_view = views[first], views[second]
        if first_view[2] <= NEAR_CLIP and second_view[2] <= NEAR_CLIP:
            continue
        if first_view[2] <= NEAR_CLIP:
            ratio = (NEAR_CLIP - first_view[2]) / (second_view[2] - first_view[2])
            first_view = tuple(first_view[i] + (second_view[i] - first_view[i]) * ratio for i in range(3))
        elif second_view[2] <= NEAR_CLIP:
            ratio = (NEAR_CLIP - second_view[2]) / (first_view[2] - second_view[2])
            second_view = tuple(second_view[i] + (first_view[i] - second_view[i]) * ratio for i in range(3))
        # Distortion bends projected edges; include intermediate points in the bounds.
        steps = 8 if pose.distortion else 1
        for step in range(steps + 1):
            ratio = step / steps
            view = tuple(first_view[i] + (second_view[i] - first_view[i]) * ratio for i in range(3))
            points.append(_screen(pose, view, aspect))
        depths.append(min(max(first_view[2], NEAR_CLIP), max(second_view[2], NEAR_CLIP)))
    if not points:
        return None
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return (min(xs), min(ys), max(xs), max(ys)), min(depths)


def _region(center_x):
    if center_x < REGION_SPLIT[0]:
        return "left"
    if center_x > REGION_SPLIT[1]:
        return "right"
    return "centre"


def _band(depth):
    if depth < DEPTH_BANDS[0]:
        return "foreground"
    if depth <= DEPTH_BANDS[1]:
        return "midground"
    return "background"


def _intersects_frame(box):
    return box[2] >= 0.0 and box[0] <= 1.0 and box[3] >= 0.0 and box[1] <= 1.0


def project_entity_uncached(pose, entity, aspect):
    screen = _box_screen(pose, entity, aspect)
    if screen is None:
        return {"state": "behind", "visible": False}
    box, nearest = screen
    center_x = (box[0] + box[2]) / 2
    center_depth = _dot(_sub(entity.center, pose.position), pose.forward)
    depth = center_depth if center_depth > NEAR_CLIP else nearest
    state = "visible" if _intersects_frame(box) else "outside"
    return {
        "state": state,
        "visible": state == "visible",
        "bbox": box,
        "center_x": center_x,
        "region": _region(center_x),
        "depth": depth,
        "band": _band(depth),
    }


def project_entity(pose, entity, aspect):
    from .ray_engine import active_ray_session
    session = active_ray_session()
    if session is not None and session.mode != 'legacy':
        return session.project_entity(pose, entity, aspect)
    return project_entity_uncached(pose, entity, aspect)


# --- occlusion -------------------------------------------------------------------------------------------------------

def character_samples(entity):
    center_x, center_y, center_z = entity.center
    half_x, half_y, _ = entity.half
    base_y = center_y - half_y
    right = entity.right
    return [
        (center_x + right[0] * half_x * column,
         base_y + 2 * half_y * row,
         center_z + right[2] * half_x * column)
        for row in SAMPLE_ROWS
        for column in SAMPLE_COLUMNS
    ]


def _ray_box(origin, direction, entity):
    """Distance along the segment (direction = target - origin) to a box, or None."""
    offset = _sub(origin, entity.center)
    local_origin = (_dot(offset, entity.right), _dot(offset, entity.up), _dot(offset, entity.forward))
    local_direction = (_dot(direction, entity.right), _dot(direction, entity.up), _dot(direction, entity.forward))
    enter, exit_ = -math.inf, math.inf
    for axis in range(3):
        start = local_origin[axis]
        step = local_direction[axis]
        half = entity.half[axis]
        if abs(step) < EPSILON:
            if start < -half or start > half:
                return None
            continue
        low = (-half - start) / step
        high = (half - start) / step
        if low > high:
            low, high = high, low
        enter = max(enter, low)
        exit_ = min(exit_, high)
        if enter > exit_:
            return None
    if exit_ < 0:
        return None
    return max(enter, 0.0)


def _ray_opaque_legacy(origin, direction, entity):
    """Intersect the exact triangle mesh used by the previs, including mannequins."""
    if entity.kind in ("opening", "placeholder"):
        return None
    import numpy as np
    from .render import occlusion_mode, opaque_triangles
    if not entity.is_character:
        mode = occlusion_mode(entity.occlusion_geometry)
        if mode not in ("solid", "components"):
            return None
        if mode == "solid" and _ray_box(origin, direction, entity) is None:
            return None
    triangles = opaque_triangles(entity)
    if not len(triangles):
        return None
    edge1 = triangles[:, 1] - triangles[:, 0]
    edge2 = triangles[:, 2] - triangles[:, 0]
    ray = np.asarray(direction, dtype=np.float64)
    h = np.cross(ray, edge2)
    det = np.einsum('ij,ij->i', edge1, h)
    valid = det > 1e-10  # Match the previs back-face culling.
    inverse = np.divide(1.0, det, out=np.zeros_like(det), where=valid)
    offset = np.asarray(origin, dtype=np.float64) - triangles[:, 0]
    u = inverse * np.einsum('ij,ij->i', offset, h)
    q = np.cross(offset, edge1)
    v = inverse * (q @ ray)
    distance = inverse * np.einsum('ij,ij->i', edge2, q)
    valid &= (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7) & (distance >= 0)
    return float(distance[valid].min()) if valid.any() else None


def _ray_opaque(origin, direction, entity):
    from .ray_engine import active_ray_session
    session = active_ray_session()
    if session is not None and session.mode != 'legacy':
        return session.ray_opaque(origin, direction, entity)
    return _ray_opaque_legacy(origin, direction, entity)


def _occlusion_legacy(pose, entity, aspect, entities):
    samples = character_samples(entity)
    in_frame = blocked = 0
    occluders = set()
    for sample in samples:
        view = _to_camera(pose, sample)
        if view[2] <= NEAR_CLIP:
            continue
        x, y = _screen(pose, view, aspect)
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            continue
        in_frame += 1
        direction = _sub(sample, pose.position)
        best = 1.0 - HIT_EPSILON
        blocker = None
        for other in entities:
            if other.key == entity.key or other.kind in ("opening", "placeholder"):
                continue
            hit = _ray_opaque(pose.position, direction, other)
            if hit is not None and hit < best:
                best = hit
                blocker = other.key
        if blocker is not None:
            blocked += 1
            occluders.add(blocker)
    return {"samples": in_frame, "blocked": blocked, "occluders": occluders,
            "fully_occluded": in_frame > 0 and blocked == in_frame}


def _occlusion(pose, entity, aspect, entities):
    from .ray_engine import active_ray_session
    session = active_ray_session()
    if session is not None and session.mode != 'legacy':
        return session.occlusion(pose, entity, aspect, entities)
    return _occlusion_legacy(pose, entity, aspect, entities)


def analyze_frame(pose, entities, aspect):
    # Local import avoids the projection <-> unified-spatial-facts import cycle.
    from .unified_spatial_facts import bounding_depth
    records = {}
    for entity in entities:
        record = project_entity(pose, entity, aspect)
        if record["state"] == "behind":
            # A single classification shared with the serializers: only a complete bounding
            # range at nonpositive camera Z proves that the entity is behind the camera.
            # Anything with geometry in front is near-plane clipped, not behind.
            bounds = bounding_depth(pose, entity, 'sampled frame')
            record["bounds_near_m"] = bounds.value['bounds_near_m']
            record["bounds_far_m"] = bounds.value['bounds_far_m']
            record["state"] = 'near_clip' if bounds.value['bounds_far_m'] > 0 else 'behind'
        if entity.is_character and record["state"] == "visible":
            record.update(_occlusion(pose, entity, aspect, entities))
            if record["fully_occluded"]:
                record["state"] = "occluded"
                record["visible"] = False
        records[entity.key] = record
    return records


# --- shots -----------------------------------------------------------------------------------------------------------

def _lerp_point(first, second, ratio):
    return (first[0] + (second[0] - first[0]) * ratio,
            first[1] + (second[1] - first[1]) * ratio,
            first[2] + (second[2] - first[2]) * ratio)


def interpolate(shot, time_s):
    """(position, look_at, fov_y) at a time inside the shot; held at the nearest keyframe outside them."""
    keys = shot.keyframes
    if time_s <= keys[0].time_s:
        key = keys[0]
        return key.position_m, key.look_at_m, key.fov_y_deg
    if time_s >= keys[-1].time_s:
        key = keys[-1]
        return key.position_m, key.look_at_m, key.fov_y_deg
    for first, second in zip(keys, keys[1:]):
        if first.time_s <= time_s <= second.time_s:
            span = second.time_s - first.time_s
            ratio = (time_s - first.time_s) / span if span > 0 else 0.0
            return (_lerp_point(first.position_m, second.position_m, ratio),
                    _lerp_point(first.look_at_m, second.look_at_m, ratio),
                    first.fov_y_deg + (second.fov_y_deg - first.fov_y_deg) * ratio)
    key = keys[-1]
    return key.position_m, key.look_at_m, key.fov_y_deg


def shot_at(shots, time_s):
    """The shot covering an absolute time, or None in a gap between shots."""
    for shot in shots:
        if shot.start_s <= time_s < shot.end_s:
            return shot
    return None


def subject_camera_keyframe(entity, subject, keyframe):
    """(position, look_at) in metres for one subject_relative keyframe of a character.

    The character's right vector from SCENE_JSON is its local +X axis; with 0 = facing +Z that axis points to
    the character's left, so it is used as the left side here. Distance is measured from the camera to the eye
    point, vertical_angle_deg positive above it.
    """
    if entity.is_rigid:
        eye = entity.center
        yaw = math.radians(entity.orientation_deg)
        forward = (math.sin(yaw), 0.0, math.cos(yaw))
        left = (math.cos(yaw), 0.0, -math.sin(yaw))
    else:
        base_y = entity.center[1] - entity.half[1]
        eye = (entity.center[0], base_y + entity.eye_height, entity.center[2])
        forward = entity.forward
        left = entity.right
    view = subject["view"]
    if view == "frontal":
        horizontal = forward
    elif view == "back":
        horizontal = (-forward[0], 0.0, -forward[2])
    else:
        sign = 1.0 if subject["side"] == "left" else -1.0
        if view == "profile":
            horizontal = (left[0] * sign, 0.0, left[2] * sign)
        else:
            root = math.sqrt(2.0)
            horizontal = ((forward[0] + left[0] * sign) / root, 0.0,
                          (forward[2] + left[2] * sign) / root)
    angle = math.radians(keyframe.vertical_angle_deg)
    run = keyframe.distance_m * math.cos(angle)
    rise = keyframe.distance_m * math.sin(angle)
    position = (round(eye[0] + horizontal[0] * run, 3),
                round(eye[1] + rise, 3),
                round(eye[2] + horizontal[2] * run, 3))
    look_at = (round(eye[0], 3), round(eye[1], 3), round(eye[2], 3))
    return position, look_at


# --- smart camera placement ------------------------------------------------------------------------------------------

class _Track:
    __slots__ = ("keyframes",)

    def __init__(self, keyframes):
        self.keyframes = keyframes


def _point_in_box(point, entity):
    offset = _sub(point, entity.center)
    local = (_dot(offset, entity.right), offset[1], _dot(offset, entity.forward))
    return (abs(local[0]) < entity.half[0] and abs(local[1]) < entity.half[1]
            and abs(local[2]) < entity.half[2])


def _camera_clear_legacy(position, entities):
    return not any(_point_in_box(position, entity) for entity in entities if entity.kind not in ("opening", "placeholder"))


def _camera_clear(position, entities):
    from .ray_engine import active_ray_session
    session = active_ray_session()
    if session is not None and session.mode != 'legacy':
        return session.camera_clear(position, entities)
    return _camera_clear_legacy(position, entities)


def _face_visible_legacy(position, landmarks, entities, subject_key):
    for point in landmarks.values():
        direction = _sub(point, position)
        for entity in entities:
            if entity.key == subject_key or entity.kind in ("opening", "placeholder"):
                continue
            hit = _ray_box(position, direction, entity)
            if hit is not None and hit < 1.0 - HIT_EPSILON:
                return False
    return True


def _face_visible(position, landmarks, entities, subject_key):
    from .ray_engine import active_ray_session
    session = active_ray_session()
    if session is not None and session.mode != 'legacy':
        return session.face_visible(position, landmarks, entities, subject_key)
    return _face_visible_legacy(position, landmarks, entities, subject_key)


def _view_angle(position, eye, facing):
    dx = position[0] - eye[0]
    dz = position[2] - eye[2]
    run = math.hypot(dx, dz)
    if run < 1e-6:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, (dx * facing[0] + dz * facing[2]) / run))))


def _view_allowed(subject, position, eye, facing):
    low, high = VIEW_ANGLE_RANGES[subject["view"]]
    return low - 1e-6 <= _view_angle(position, eye, facing) <= high + 1e-6


def _trajectory_valid(keyframes, entity, entities, subject, times, check_face, motion=None):
    eye = keyframes[0].look_at_m
    landmarks = face_landmarks(entity) if check_face else None
    track = _Track(keyframes)
    from .ray_engine import active_ray_session
    session = active_ray_session()
    if motion and not _metric_positions_clear(keyframes, sorted(set(times + [key.time_s for key in keyframes])),
                                              motion.collision_entities(), motion):
        return False
    for time_s in times:
        position, target, _ = interpolate(track, time_s)
        actual_entities = motion.entities_at(time_s) if motion else entities
        actual = next((e for e in actual_entities if e.key == entity.key), entity)
        if not _camera_clear(position, motion.collision_entities() if motion else entities):
            return False
        if motion and not motion.camera_clear(position, time_s):
            return False
        # A shot's requested view describes its initial placement. A later body turn
        # may deliberately take the face out of view; it must not move the camera.
        turned = motion and (_dot(actual.forward, entity.forward) < 1.0 - 1e-8)
        if turned:
            continue
        if actual.is_rigid:
            angle = math.radians(actual.orientation_deg)
            allowed = _view_allowed(subject, position, target, (math.sin(angle), 0, math.cos(angle)))
        elif session is not None and session.mode != 'legacy':
            allowed = session.view_allowed(subject, position, target, actual.forward)
        else:
            allowed = _view_allowed(subject, position, target, actual.forward)
        if not allowed:
            return False
        if check_face and not _face_visible(position, face_landmarks(actual) if motion else landmarks, actual_entities, entity.key):
            return False
    return True


def _apply_correction(entity, keyframes, scale, lateral, height, fov_limit=None):
    corrected = []
    clamped = False
    max_fov = FOV_LIMITS[1] if fov_limit is None else fov_limit
    for key in keyframes:
        eye = key.look_at_m
        offset = _sub(key.position_m, eye)
        distance = math.sqrt(_dot(offset, offset))
        if distance <= EPSILON:
            corrected.append(key)
            continue
        direction = (offset[0] / distance, offset[1] / distance, offset[2] / distance)
        position = (eye[0] + direction[0] * distance * scale + entity.right[0] * lateral,
                    eye[1] + direction[1] * distance * scale + height,
                    eye[2] + direction[2] * distance * scale + entity.right[2] * lateral)
        new_distance = math.sqrt((position[0] - eye[0]) ** 2 + (position[1] - eye[1]) ** 2
                                 + (position[2] - eye[2]) ** 2)
        fov = (math.degrees(2 * math.atan(math.tan(math.radians(key.fov_y_deg) / 2)
                                          * distance / new_distance))
               if new_distance > EPSILON else max_fov)
        if new_distance <= EPSILON:
            clamped = True
        if fov < FOV_LIMITS[0]:
            fov = FOV_LIMITS[0]
            clamped = True
        if fov > max_fov:
            fov = max_fov
            clamped = True
        corrected.append(Keyframe(key.time_s, tuple(round(value, 3) for value in position), eye, round(fov, 2)))
    return corrected, clamped


def _correction_candidates():
    yield [(scale, 0.0, 0.0) for scale in DISTANCE_SCALES]
    lateral_candidates = []
    for lateral in LATERAL_STEPS:
        for sign in (-1.0, 1.0):
            for scale in SEARCH_DISTANCES:
                lateral_candidates.append((scale, sign * lateral, 0.0))
    lateral_candidates.sort(key=lambda item: (1.0 - item[0]) + 1.5 * abs(item[1]))
    yield lateral_candidates
    height_candidates = []
    for height in HEIGHT_STEPS:
        for sign in (-1.0, 1.0):
            for lateral in SEARCH_LATERALS:
                for lateral_sign in ((-1.0, 1.0) if lateral else (1.0,)):
                    for scale in SEARCH_DISTANCES:
                        height_candidates.append((scale, lateral_sign * lateral, sign * height))
    height_candidates.sort(key=lambda item: (1.0 - item[0]) + 1.5 * abs(item[1]) + 2.0 * abs(item[2]))
    yield height_candidates


def _sample_times(times):
    if len(times) <= SAMPLE_LIMIT:
        return times
    step = max(1, len(times) // (SAMPLE_LIMIT - 1))
    sample = times[::step]
    if sample[-1] != times[-1]:
        sample.append(times[-1])
    return sample


def _shot_times(shot, duration_s):
    frame_count = max(0, round(duration_s * FPS))
    return [index / FPS for index in range(frame_count) if shot.start_s <= index / FPS < shot.end_s]


def _search_correction(shot, entity, entities, keyframes, times, check_face, motion=None, fov_limit=None):
    eye = keyframes[0].look_at_m
    base_distance = sum(_length(_sub(key.position_m, eye)) for key in keyframes) / len(keyframes)
    sample = _sample_times(times)
    from .raster_backend import active_performance
    performance = active_performance()
    for candidates in _correction_candidates():
        for scale, lateral, height in candidates:
            if performance is not None:
                performance.count('SUBJECT_CORRECTION_CANDIDATES')
            corrected, clamped = _apply_correction(entity, keyframes, scale,
                                                   lateral * base_distance, height * base_distance, fov_limit)
            if not _trajectory_valid(corrected, entity, entities, shot.subject, sample, check_face, motion):
                continue
            if not _trajectory_valid(corrected, entity, entities, shot.subject, times, check_face, motion):
                continue
            return corrected, (lateral * base_distance, height * base_distance), clamped
    return None


def _correction_note(shot, keyframes, corrected, offsets, clamped):
    eye = keyframes[0].look_at_m
    old_distance = sum(_length(_sub(key.position_m, eye)) for key in keyframes) / len(keyframes)
    new_distance = sum(_length(_sub(key.position_m, eye)) for key in corrected) / len(corrected)
    old_fov = sum(key.fov_y_deg for key in keyframes) / len(keyframes)
    new_fov = sum(key.fov_y_deg for key in corrected) / len(corrected)
    note = (f"{shot.shot_id}: the face was blocked at the authored camera; corrected to "
            f"distance {old_distance:.2f} -> {new_distance:.2f} m, lateral {offsets[0]:.2f} m, "
            f"height {offsets[1]:.2f} m, fov_y {old_fov:.1f} -> {new_fov:.1f} deg.")
    if clamped:
        note += " The compensated fov_y reached its limit, so the framing changed."
    return note


# Metric correction translates the whole camera track and its targets by the same vector.
# This preserves the authored orientation, field of view and relative motion exactly.
METRIC_MAX_SHIFT = 3.0
METRIC_STEP = 0.1
METRIC_TRAVEL_M = 1.0  # a longer move is an approach through the scene
METRIC_PASSING_S = 0.5  # how long a person leaving the frame may be covered on the way


def _metric_offsets():
    directions = []
    for x in (-1, 0, 1):
        for y in (-1, 0, 1):
            for z in (-1, 0, 1):
                if (x, y, z) != (0, 0, 0):
                    length = math.sqrt(x*x + y*y + z*z)
                    directions.append((x / length, y / length, z / length))
    for step in range(1, round(METRIC_MAX_SHIFT / METRIC_STEP) + 1):
        distance = step * METRIC_STEP
        for direction in directions:
            yield direction, distance


def _metric_track(keyframes, offset):
    return [Keyframe(key.time_s, _add(key.position_m, offset), _add(key.look_at_m, offset), key.fov_y_deg)
            for key in keyframes]


def _metric_positions_clear(keyframes, times, entities, motion=None):
    # The swept line segment is tested, so a thin object between frame times cannot be missed.
    physical = [e for e in entities if e.kind not in ("opening", "placeholder")]
    track = _Track(keyframes)
    positions = [interpolate(track, t)[0] for t in times]
    from .ray_engine import active_ray_session
    session = active_ray_session()
    if session is not None and session.mode != 'legacy':
        if not session.positions_clear(positions, physical):
            return False
        if not session.segments_clear(positions, physical):
            return False
        if motion is not None and not motion.camera_path_clear(list(zip(times, positions))):
            return False
        return True
    for position in positions:
        if not _camera_clear(position, physical):
            return False
    for start, end in zip(positions, positions[1:]):
        direction = _sub(end, start)
        for entity in physical:
            hit = _ray_box(start, direction, entity)
            if hit is not None and hit <= 1.0:
                return False
    if motion is not None and not motion.camera_path_clear(list(zip(times, positions))):
        return False
    return True


def _metric_targets(keyframes, times, characters, aspect, motion=None):
    track = _Track(keyframes)
    targets = []
    for time in times:
        position, target, fov = interpolate(track, time)
        pose = CameraPose(position, target, fov, calibrated=False)
        actual = motion.entities_at(time) if motion else characters
        targets.append([entity for entity in actual if entity.is_human and entity.present and project_entity(pose, entity, aspect)["visible"]])
    return targets


def _metric_visibility_ok(keyframes, times, targets, entities, aspect, motion=None):
    track = _Track(keyframes)
    from .raster_backend import active_performance
    performance = active_performance()
    for time, relevant in zip(times, targets):
        if performance is not None:
            performance.count('METRIC_VISIBILITY')
        if not relevant:
            continue
        position, target, fov = interpolate(track, time)
        pose = CameraPose(position, target, fov, calibrated=False)
        current = motion.entities_at(time) if motion else entities
        current_by_id = {entity.key: entity for entity in current}
        for original in relevant:
            entity = current_by_id[original.key]
            if not project_entity(pose, entity, aspect)["visible"]:
                return False
            result = _occlusion(pose, entity, aspect, current)
            if result["fully_occluded"]:
                return False
    return True


def _ignore_passing(keyframes, times, targets, entities, aspect, motion=None):
    """Targets without people who are briefly covered while an approaching camera leaves them behind.

    Such a person was clearly seen at the start and is out of the frame at the end. Moving the whole path
    for them would spoil the final position, so only longer occlusions count. Returns (targets, char_ids).
    """
    travel = sum(_length(_sub(b.position_m, a.position_m)) for a, b in zip(keyframes, keyframes[1:]))
    if travel < METRIC_TRAVEL_M or len(times) < 2:
        return targets, []
    leaving = {entity.key for entity in targets[0]} - {entity.key for entity in targets[-1]}
    covered = {}
    for index, (time, relevant) in enumerate(zip(times, targets)):
        for entity in relevant:
            if entity.key in leaving and not _metric_visibility_ok(keyframes, [time], [[entity]], entities, aspect, motion):
                covered.setdefault(entity.key, []).append(index)
    step = (times[-1] - times[0]) / (len(times) - 1)
    passing = {key: set(found) for key, found in covered.items()
               if 0 not in found and len(found) * step <= METRIC_PASSING_S}
    if not passing:
        return targets, []
    kept = [[entity for entity in relevant if index not in passing.get(entity.key, ())]
            for index, relevant in enumerate(targets)]
    return kept, sorted(passing)


def _escape_moving_objects(keyframes, path_times, sample_path_times, times, targets, sample_times, sample_targets,
                           entities, collision_entities, aspect, motion):
    """Move the camera path outside large moving objects, still aimed at the authored points.

    A vessel can be far larger than the few metres of the ordinary metric search, so the reach
    is the size of the moving objects themselves. Rooms without them are not affected.
    """
    moving = getattr(motion, "rigid", None)
    if not moving:
        return None
    reach = 2 * max(_length(track.entity.half) for track in moving.values())
    distances = [METRIC_MAX_SHIFT]
    while distances[-1] < reach:
        distances.append(distances[-1] * 1.25)
    directions = [direction for direction, distance in _metric_offsets() if distance == METRIC_STEP]
    for distance in distances:
        for direction in directions:
            offset = _scale(direction, distance)
            track = [Keyframe(key.time_s, _add(key.position_m, offset), key.look_at_m, key.fov_y_deg)
                     for key in keyframes]
            if any(_length(_sub(key.look_at_m, key.position_m)) <= NEAR_CLIP for key in track):
                continue
            if (_metric_positions_clear(track, sample_path_times, collision_entities, motion)
                    and _metric_visibility_ok(track, sample_times, sample_targets, entities, aspect, motion)
                    and _metric_positions_clear(track, path_times, collision_entities, motion)
                    and _metric_visibility_ok(track, times, targets, entities, aspect, motion)):
                return track
    return None


def _prepare_metric(shot, entities, aspect, duration_s, motion=None):
    times = _shot_times(shot, duration_s)
    authored = shot.keyframes
    if not times:
        return authored, "not_checked", None
    # Keyframes and both shot endpoints split the piecewise-linear continuous track.
    path_times = sorted(set(times + [shot.start_s, shot.end_s] +
                            [key.time_s for key in authored if shot.start_s < key.time_s < shot.end_s]))
    characters = [entity for entity in entities if entity.is_human and entity.present]
    targets = _metric_targets(authored, times, characters, aspect, motion)
    collision_entities = motion.collision_entities() if motion else entities
    clear = _metric_positions_clear(authored, path_times, collision_entities, motion)
    visible = _metric_visibility_ok(authored, times, targets, entities, aspect, motion)
    if clear and visible:
        return authored, "ok", None
    if clear:
        kept, passing = _ignore_passing(authored, times, targets, entities, aspect, motion)
        if passing and _metric_visibility_ok(authored, times, kept, entities, aspect, motion):
            return authored, "ok", (f"{shot.shot_id}: metric camera kept as authored; {', '.join(passing)} briefly "
                                    "covered while leaving the frame.")
    # Search on sampled frame times, then verify the chosen shift on every frame.
    sample_times = _sample_times(times)
    sample_path_times = _sample_times(path_times)
    sample_targets = targets if sample_times is times else _metric_targets(authored, sample_times, characters,
                                                                          aspect, motion)
    best = None
    from .raster_backend import active_performance
    performance = active_performance()
    for direction, distance in _metric_offsets():
        if performance is not None:
            performance.count('METRIC_CANDIDATES')
        if best is not None and distance > best[0] + METRIC_STEP:
            break
        offset = _scale(direction, distance)
        candidate = _metric_track(authored, offset)
        if not _metric_positions_clear(candidate, sample_path_times, collision_entities, motion):
            continue
        if not _metric_visibility_ok(candidate, sample_times, sample_targets, entities, aspect, motion):
            continue
        # Refine the first valid sampled direction to reduce the shift. The grid bounds
        # the search; refinement does not claim a global continuous optimum.
        low, high = max(0.0, distance - METRIC_STEP), distance
        for _ in range(8):
            middle = (low + high) / 2
            trial = _metric_track(authored, _scale(direction, middle))
            if (_metric_positions_clear(trial, sample_path_times, collision_entities, motion) and
                    _metric_visibility_ok(trial, sample_times, sample_targets, entities, aspect, motion)):
                high = middle
            else:
                low = middle
        full = _metric_track(authored, _scale(direction, high))
        if not _metric_positions_clear(full, path_times, collision_entities, motion):
            continue
        if not _metric_visibility_ok(full, times, targets, entities, aspect, motion):
            continue
        if best is None or high < best[0]:
            best = (high, direction)
    if best is not None:
        offset = _scale(best[1], best[0])
        candidate = _metric_track(authored, offset)
        note = (f"{shot.shot_id}: metric camera corrected by translation "
                f"({_metres(offset)}); direction, fov and trajectory shape preserved; "
                "in-frame characters checked with sampled visibility at each rendered frame; "
                "shift minimized over sampled directions.")
        return candidate, "corrected", note
    if not clear:
        escaped = _escape_moving_objects(authored, path_times, sample_path_times, times, targets, sample_times,
                                         sample_targets, entities, collision_entities, aspect, motion)
        if escaped is not None:
            offset = _sub(escaped[0].position_m, authored[0].position_m)
            note = (f"{shot.shot_id}: the authored metric camera crosses a moving object; its path was moved outside "
                    f"({_metres(offset)}); the look-at points, fov and path shape are preserved.")
            return escaped, "corrected", note
    note = (f"{shot.shot_id}: no metric camera placement found within {METRIC_MAX_SHIFT:g} m "
            "by the sampled translation search; authored camera retained, collision or visibility remains unresolved.")
    return authored, "no_placement", note


def _subject_keyframe_at(shot, time_s):
    """Interpolate the authored distance, vertical angle and fov inside a subject shot."""
    keys = shot.keyframes
    if time_s <= keys[0].time_s:
        key = keys[0]
        return key.distance_m, key.vertical_angle_deg, key.fov_y_deg
    if time_s >= keys[-1].time_s:
        key = keys[-1]
        return key.distance_m, key.vertical_angle_deg, key.fov_y_deg
    for first, second in zip(keys, keys[1:]):
        if first.time_s <= time_s <= second.time_s:
            span = second.time_s - first.time_s
            ratio = (time_s - first.time_s) / span if span > 0 else 0.0
            return (first.distance_m + (second.distance_m - first.distance_m) * ratio,
                    first.vertical_angle_deg + (second.vertical_angle_deg - first.vertical_angle_deg) * ratio,
                    first.fov_y_deg + (second.fov_y_deg - first.fov_y_deg) * ratio)
    key = keys[-1]
    return key.distance_m, key.vertical_angle_deg, key.fov_y_deg


def _subject_moves_during_shot(motion, char_id, shot):
    track = motion.timelines.get(char_id)
    if track is None:
        return False
    segments = [segment for segment in track.segments
                if segment.end_s > shot.start_s + 1e-9 and segment.start_s < shot.end_s - 1e-9]
    times = {shot.start_s, shot.end_s}
    for segment in segments:
        start = max(shot.start_s, segment.start_s)
        end = min(shot.end_s, segment.end_s)
        times.update((start, (start + end) / 2, end))
    positions = [next((item.center for item in motion.entities_at(t) if item.key == char_id), None)
                 for t in sorted(times)]
    return bool(positions and positions[0] is not None and
                any(position is not None and _length(_sub(position, positions[0])) > 1e-8
                    for position in positions[1:]))


def _subject_follow_keyframes(shot, char_id, motion, duration_s):
    """Follow translation in the world basis established at the start of the shot."""
    times = sorted(set(_shot_times(shot, duration_s) + [shot.start_s, shot.end_s] +
                       [key.time_s for key in shot.keyframes]))
    if not times:
        return None
    keyframes = []
    initial = next((item for item in motion.entities_at(shot.start_s) if item.key == char_id), None)
    for time_s in times:
        entity = next((item for item in motion.entities_at(time_s) if item.key == char_id), None)
        if entity is None:
            return None
        if initial is not None:
            from copy import copy
            entity = copy(entity)
            entity.orientation_deg = initial.orientation_deg
            entity.forward = initial.forward
            entity.right = initial.right
        distance, angle, fov = _subject_keyframe_at(shot, time_s)
        position, look_at = subject_camera_keyframe(
            entity, shot.subject, SubjectKeyframe(time_s, distance, angle, fov, {}))
        keyframes.append(Keyframe(time_s, position, look_at, fov))
    return keyframes or None


def prepare_camera(camera, scene, duration_s, motion=None, projection=None, registry=None):
    """Turn subject_relative shots into world keyframes and keep the target face reachable.

    Metric shots are checked and translated as a whole when needed. Subject shots that show the whole face
    keep their keyframes; otherwise one distance/lateral/height correction is applied to the whole shot, with
    fov_y compensated for the framing, so the camera stays smooth and static shots stay static. The outcome of
    every such shot and the keyframes it was authored with are kept in Camera.placement for the debug map.
    """
    notes = list(camera.notes)
    fov_limit = projection.fov_limit_deg if projection is not None else None
    entities = scene_entities(scene, [], registry)
    characters = {entity.key: entity for entity in entities if entity.is_character}
    placement = {}
    shots = []
    for shot in camera.shots:
        if shot.mode == "ots":
            from .ots_camera import solve_ots, follow_ots
            ots_entities = motion.entities_at(shot.start_s) if motion else entities
            ots_characters = {entity.key: entity for entity in ots_entities if entity.is_character}
            for role in ("foreground_id", "target_id"):
                key = shot.document.get(role)
            keyframes, record = solve_ots(shot, ots_characters, ots_entities, camera.aspect, duration_s)
            if motion:
                fg_id = shot.document['foreground_id'].strip()
                target_id = shot.document['target_id'].strip()
                if (_subject_moves_during_shot(motion, fg_id, shot)
                        or _subject_moves_during_shot(motion, target_id, shot)):
                    followed = follow_ots(shot, keyframes, record, motion, duration_s, camera.aspect)
                    if followed is not None:
                        keyframes = followed
                        record["authored_movement"] = record["movement"]
                        record["movement"] = "follow"
                        record["note"] += (" The camera follows translation; the shot-start OTS composition "
                                           "is not re-solved after movement or turns.")
            if motion:
                times = sorted(set(_shot_times(shot, duration_s) + [shot.start_s, shot.end_s] +
                                   [key.time_s for key in keyframes]))
                if not _metric_positions_clear(keyframes, times, motion.collision_entities(), motion):
                    record["note"] += (" The camera path crosses a moving subject and no clear placement was "
                                       "found; the camera is kept.")
            placement[shot.shot_id] = record
            notes.append(record["note"])
            shots.append(CameraShot(shot.shot_id, shot.start_s, shot.end_s, shot.mode, keyframes,
                                    None, shot.document))
            continue
        if shot.mode == "metric":
            keyframes, status, note = _prepare_metric(shot, entities, camera.aspect, duration_s, motion) if motion else _prepare_metric(shot, entities, camera.aspect, duration_s)
            placement[shot.shot_id] = {"status": status, "note": note, "authored": shot.keyframes}
            if note:
                notes.append(note)
            if status == "corrected":
                # The correction is one translation of the camera path and one of its targets.
                # Apply them to every original keyframe, including unsorted or duplicate times.
                for field in ("position_m", "look_at_m"):
                    shift = _sub(getattr(keyframes[0], field), getattr(shot.keyframes[0], field))
                    for raw in shot.document["keyframes"]:
                        raw[field] = [raw[field][i] + shift[i] for i in range(3)]
            shots.append(CameraShot(shot.shot_id, shot.start_s, shot.end_s, shot.mode, keyframes,
                                    shot.subject, shot.document))
            continue
        if shot.mode != "subject_relative":
            shots.append(shot)
            continue
        char_id = shot.subject["char_id"]
        entity = characters.get(char_id)
        if entity is None:
            raise CameraError(f"SpatialDirector Render: {shot.shot_id} looks at character '{char_id}', which is "
                              "not in SCENE_JSON with a position and a size.")
        if not entity.present:
            notes.append(f"{shot.shot_id}: subject '{entity.label}' is not present in the take.")
        if motion:
            entity = next((e for e in motion.entities_at(shot.start_s) if e.key == char_id), entity)
        authored_world = []
        for key in shot.keyframes:
            position, look_at = subject_camera_keyframe(entity, shot.subject, key)
            authored_world.append(Keyframe(key.time_s, position, look_at, key.fov_y_deg))
        follow = _subject_follow_keyframes(shot, char_id, motion, duration_s) if motion and \
            _subject_moves_during_shot(motion, char_id, shot) else None
        if follow is not None:
            keyframes = follow
            notes.append(f"{shot.shot_id}: the camera follows the subject's position in the shot-start world basis.")
        else:
            keyframes = authored_world
        times = _shot_times(shot, duration_s)
        if times:
            times = sorted(set(times + [shot.start_s]))
        status = "not_checked"
        note = None
        if times:
            check_face = entity.is_human and shot.subject["view"] in FACE_CHECK_VIEWS
            if not _trajectory_valid(keyframes, entity, entities, shot.subject, times, check_face, motion):
                found = _search_correction(shot, entity, entities, keyframes, times, check_face, motion, fov_limit) if motion else _search_correction(shot, entity, entities, keyframes, times, check_face, fov_limit=fov_limit)
                if found is None:
                    status = "no_placement"
                    note = (f"{shot.shot_id}: no camera placement keeps the face visible and the camera "
                            "outside geometry; the authored camera is kept unchanged.")
                    notes.append(note)
                else:
                    status = "corrected"
                    corrected, offsets, clamped = found
                    note = _correction_note(shot, keyframes, corrected, offsets, clamped)
                    notes.append(note)
                    keyframes = corrected
            else:
                status = "ok"
        placement[shot.shot_id] = {"status": status, "note": note, "authored": authored_world,
                                   "follow": follow is not None}
        if follow is None:
            for subject_key, world in zip(shot.keyframes, keyframes):
                subject_key.document["position_m"] = list(world.position_m)
                subject_key.document["look_at_m"] = list(world.look_at_m)
                subject_key.document["fov_y_deg"] = world.fov_y_deg
        else:
            # A following camera has world keyframes at frame times, not only at
            # the authored relative keyframes. Preserve the subject-relative
            # fields while exposing the actual track in the same keyframe array.
            documented = []
            for world in keyframes:
                distance, angle, _ = _subject_keyframe_at(shot, world.time_s)
                documented.append({"time_s": world.time_s, "distance_m": distance,
                                   "vertical_angle_deg": angle, "fov_y_deg": world.fov_y_deg,
                                   "position_m": list(world.position_m), "look_at_m": list(world.look_at_m)})
            shot.document["keyframes"] = documented
        shots.append(CameraShot(shot.shot_id, shot.start_s, shot.end_s, shot.mode, keyframes,
                                shot.subject, shot.document))
    return Camera(camera.document, camera.schema, camera.duration_s, camera.aspect, camera.aspect_text,
                  shots, notes, placement)


def analyze_scene(scene, camera, duration_s, perspective=None, cinematic_motion=False, motion_strength=0,
                  wide_dolly_zoom=False, wide_dolly_amount=100):
    from .character_motion import CharacterMotion
    from .rigid_motion import CombinedMotion
    if wide_dolly_zoom:
        # A plain lens: DEBUG_DATA readers rebuild the camera from position, look-at and fov_y_deg alone.
        from .wide_dolly import WIDE_PROJECTION
        profile = WIDE_PROJECTION
    elif perspective is None:
        profile = LEGACY_PROJECTION
    else:
        profile = perspective if isinstance(perspective, ProjectionProfile) else projection_profile(perspective)
    projection = profile._asdict()
    registry = EntityRegistry.from_scene(scene)
    initial_entities = scene_entities(scene, [], registry)
    try:
        from .rigid_motion import rigid_actions_to_tracks
        compiled_notes = rigid_actions_to_tracks(initial_entities, camera.document, duration_s)
        if "object_tracks" in camera.document:
            motion = CombinedMotion(initial_entities, camera.document.get("character_actions", []), camera.document["object_tracks"], duration_s)
            # Later stages read the tracks from the camera document: give them only the usable ones.
            camera.document["object_tracks"] = motion.clean_tracks
        else:
            motion = CharacterMotion(initial_entities, camera.document.get("character_actions", []), duration_s)
            if motion.turned_seats or motion.carried_objects():
                # A seated person's chair and the things a person holds move with them and are published
                # like any other moving object.
                motion = CombinedMotion(initial_entities, camera.document["character_actions"], [], duration_s)
                camera.document["object_tracks"] = motion.clean_tracks
    except (ValueError, TypeError) as error:
        raise CameraError(f"SpatialDirector Render: invalid character_actions: {error}") from error
    active_motion = motion if any(track.segments for track in motion.timelines.values()) else None
    from .raster_backend import active_performance
    performance = active_performance()
    if performance is not None:
        with performance.measure('SMART_CAMERA_TOTAL'):
            camera = prepare_camera(camera, scene, duration_s, active_motion, profile, registry)
    else:
        camera = prepare_camera(camera, scene, duration_s, active_motion, profile, registry)
    if cinematic_motion and motion_strength is not None and motion_strength > 0:
        from .cinematic_motion import apply_cinematic_motion
        if performance is not None:
            with performance.measure('CINEMATIC_MOTION'):
                camera = apply_cinematic_motion(
                    camera=camera,
                    entities=initial_entities,
                    duration_s=duration_s,
                    motion=active_motion,
                    projection=profile,
                    strength=motion_strength,
                )
        else:
            camera = apply_cinematic_motion(
                camera=camera,
                entities=initial_entities,
                duration_s=duration_s,
                motion=active_motion,
                projection=profile,
                strength=motion_strength,
            )
    if wide_dolly_zoom:
        from .wide_dolly import apply_wide_dolly
        camera = apply_wide_dolly(camera, initial_entities, duration_s, active_motion, wide_dolly_amount,
                                  scene.get("scene_type", "INTERIOR"))
    camera_document = camera.document
    if any(record.get("cinematic_motion") or record.get("wide_dolly")
           for record in (camera.placement.get(shot.shot_id) or {} for shot in camera.shots)):
        from .cinematic_motion import export_camera_document
        camera_document = export_camera_document(camera)
    notes = list(camera.notes)
    tracked_objects = set(motion.rigid) if isinstance(motion, CombinedMotion) else set()
    for item in scene.get("characters", []):
        if (isinstance(item, dict) and item.get("subject_type") == "OBJECT"
                and item.get("moves_during_take") is True and item.get("char_id") not in tracked_objects):
            notes.append(f"OBJECT {item.get('char_id')!r} is marked as moving but has no object_tracks; its initial pose is held.")
    notes.extend(compiled_notes)
    notes.extend(getattr(motion, "skipped", ()))
    notes.extend(f"character action {result['index']}: {result['reason']}" for result in motion.results
                 if result['status'] != 'completed' and result['reason'])
    entities = scene_entities(scene, notes, registry)
    if not entities:
        notes.append("scene: SCENE_JSON holds no box with a position and a size; nothing is projected.")
    if scene.get("schema") != SCENE_SCHEMA:
        notes.append(f"scene schema is {scene.get('schema') or 'missing'}, expected {SCENE_SCHEMA}.")
    frame_count = max(0, round(duration_s * FPS))
    if duration_s > 0 and abs(duration_s * FPS - round(duration_s * FPS)) > 1e-6:
        notes.append(f"DURATION {duration_s:g} s is not a whole number of frames at {FPS} fps; "
                     f"{frame_count} frames are used.")
    frames = []
    last_pose = last_entities = None
    for index in range(frame_count):
        time_s = index / FPS
        shot = shot_at(camera.shots, time_s)
        frame = {"frame_index": index, "time_s": time_s, "shot": shot,
                 "shot_id": shot.shot_id if shot is not None else None,
                 "position": None, "target": None, "fov_y_deg": None, "entities": {},
                 "projection": projection}
        actual_entities = active_motion.entities_at(time_s) if active_motion else entities
        if active_motion:
            frame["scene_entities"] = actual_entities
            frame["character_signature"] = active_motion.signature_at(time_s)
        if shot is not None and shot.mode in SUPPORTED_MODES:
            position, target, fov = interpolate(shot, time_s)
            try:
                pose = CameraPose(position, target, fov, tangent_scale=projection["fov_tangent_scale"],
                                  distortion=projection["barrel_distortion"])
            except ProjectionError as error:
                raise ProjectionError(f"SpatialDirector Render: {shot.shot_id} at {time_s:.2f} s: {error}.") from error
            pose_key = (position, target, fov, frame.get("character_signature"))
            if pose_key != last_pose:
                last_entities = analyze_frame(pose, actual_entities, DEFAULT_ASPECT)
                last_pose = pose_key
            frame.update(position=position, target=target, fov_y_deg=fov,
                         entities=deepcopy(last_entities))
        frames.append(frame)
    shots = []
    for shot in camera.shots:
        shot_frames = [frame for frame in frames if frame["shot"] is shot]
        shots.append({"shot": shot, "entities": entities, "evaluated": shot.mode in SUPPORTED_MODES,
                      "frames": shot_frames, "placement": camera.placement.get(shot.shot_id, {})})
        if shot.mode in SUPPORTED_MODES and not shot_frames:
            notes.append(f"{shot.shot_id}: no frame falls inside the take.")
    _shot_timeline(camera, duration_s, notes)
    return {
        "scene": scene,
        "scene_schema": scene.get("schema"),
        "duration_s": duration_s,
        "fps": FPS,
        "frame_count": frame_count,
        "aspect": DEFAULT_ASPECT,
        "aspect_text": "16:9",
        "projection": projection,
        "camera_schema": camera.schema,
        "camera_duration_s": camera.duration_s,
        "camera_document": camera_document,
        "placement": camera.placement,
        "frames": frames,
        "shots": shots,
        "entities": entities,
        "entity_registry": registry,
        "character_motion": motion.results,
        "animated_object_ids": sorted(motion.rigid) if isinstance(motion, CombinedMotion) else [],
        "notes": notes,
    }


def summarize_shot(analysis):
    """Per entity: frame counts, screen extents, regions and depth bands across the shot."""
    summaries = []
    for entity in analysis["entities"]:
        records = [frame["entities"][entity.key] for frame in analysis["frames"]]
        visible = [record for record in records if record["visible"]]
        blocked_frames = 0
        max_blocked = 0.0
        for record in records:
            samples = record.get("samples", 0)
            blocked = record.get("blocked", 0)
            if samples and blocked:
                blocked_frames += 1
                max_blocked = max(max_blocked, blocked / samples)
        summary = {
            "entity": entity,
            "frames": len(records),
            "visible": len(visible),
            "occluded": sum(1 for record in records if record["state"] == "occluded"),
            "outside": sum(1 for record in records if record["state"] == "outside"),
            "behind": sum(1 for record in records if record["state"] == "behind"),
            "near_clip": sum(1 for record in records if record["state"] == "near_clip"),
            "blocked": blocked_frames,
            "max_blocked": max_blocked,
            "bbox": None,
            "regions": [],
            "bands": [],
            "occluders": [],
        }
        if visible:
            summary["bbox"] = (min(record["bbox"][0] for record in visible),
                               min(record["bbox"][1] for record in visible),
                               max(record["bbox"][2] for record in visible),
                               max(record["bbox"][3] for record in visible))
            touched = {record["region"] for record in visible}
            summary["regions"] = [name for name in REGION_ORDER if name in touched]
            touched = {record["band"] for record in visible}
            summary["bands"] = [name for name in BAND_ORDER if name in touched]
        occluders = set()
        for record in records:
            occluders.update(record.get("occluders", ()))
        summary["occluders"] = sorted(occluders)
        in_view = [record for record in records
                   if record.get("state") in ("visible", "occluded") and "bbox" in record]
        summary["in_view"] = len(in_view)
        if in_view:
            summary["projected_bbox"] = (min(record["bbox"][0] for record in in_view),
                                         min(record["bbox"][1] for record in in_view),
                                         max(record["bbox"][2] for record in in_view),
                                         max(record["bbox"][3] for record in in_view))
            summary["projected_regions"] = [name for name in REGION_ORDER
                                            if name in {record["region"] for record in in_view}]
            summary["projected_bands"] = [name for name in BAND_ORDER
                                          if name in {record["band"] for record in in_view}]
            summary["depth_min"] = min(record["depth"] for record in in_view)
            summary["depth_max"] = max(record["depth"] for record in in_view)
        else:
            summary["projected_bbox"] = None
            summary["projected_regions"] = []
            summary["projected_bands"] = []
            summary["depth_min"] = None
            summary["depth_max"] = None
        summaries.append(summary)
    return summaries


def _shot_timeline(camera, duration_s, notes):
    shots = camera.shots
    if duration_s <= 0:
        notes.append("DURATION is 0 or missing; shot coverage is not compared with the take.")
        return
    if shots[0].start_s > 1e-9:
        notes.append(f"shots start at {shots[0].start_s:g} s, not at 0 s.")
    if shots[-1].end_s < duration_s - 1e-9:
        notes.append(f"shots end at {shots[-1].end_s:g} s, before the take's {duration_s:g} s.")
    if shots[-1].end_s > duration_s + 1e-9:
        notes.append(f"shots run to {shots[-1].end_s:g} s, past the take's {duration_s:g} s; "
                     "later frames are not rendered.")
    for first, second in zip(shots, shots[1:]):
        if second.start_s < first.end_s - 1e-9:
            notes.append(f"{first.shot_id} and {second.shot_id} overlap; each is projected on its own keyframes.")
        elif second.start_s > first.end_s + 1e-9:
            notes.append(f"no shot covers {first.end_s:g}-{second.start_s:g} s.")
    if camera.duration_s is not None and abs(camera.duration_s - duration_s) > 1e-6:
        notes.append(f"camera duration_s is {camera.duration_s:g} s but DURATION is {duration_s:g} s.")


def read_scene(text):
    if not (text or "").strip():
        raise ProjectionError("SpatialDirector Render: SCENE_JSON is empty; connect SpatialDirector Packet's "
                              "SCENE_JSON.")
    try:
        scene = json.loads(text)
    except json.JSONDecodeError as error:
        raise ProjectionError(f"SpatialDirector Render: SCENE_JSON is not valid JSON "
                              f"(line {error.lineno}, column {error.colno}: {error.msg}).") from error
    if not isinstance(scene, dict):
        raise ProjectionError("SpatialDirector Render: SCENE_JSON does not hold a JSON object.")
    if "scene_type" in scene or any(item.get("subject_type") == "OBJECT" for item in _items(scene.get("characters"))):
        from .packet import _validate_scene_types
        _validate_scene_types(scene, scene.get("scene_id", "SCENE_JSON"))
    return scene


def _metres(point):
    return "(" + ", ".join(f"{value:g}" for value in point) + ")"
