"""Compact per-frame native Picture masks for explicitly bound walls.

Pure data structures and geometry-free helpers. This module never imports ComfyUI,
BFS or a renderer at import time; ``render.py`` feeds one raster pass into
``build_wall_lut`` and ``SpatialDirector Render`` publishes the immutable packet as
its ``SPATIAL_MASKS`` output.

The packet is one uint8 code map per aligned previs frame:

* ``0``    - outside the wall control (floor, background, characters, objects,
              walls without an explicit native Picture, decorative proxy cover);
* ``1..9`` - the native MiniMax H3 ``<Picture n>`` ordinal of the visible wall.

The codes are assigned in the same z-buffered surface buffer that produced the
previs RGB, so an opaque character or object in front of a wall naturally hides
the wall code. No SAM, bounding box, colour threshold, text or second render is
used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re

import numpy as np

SCHEMA = "spatialdirector.spatial_masks/1"
MAX_NATIVE_PICTURE = 9

_PICTURE = re.compile(
    r"(?:<\s*Picture\s+([1-9])\s*>|Picture\s+([1-9]))",
    flags=re.IGNORECASE,
)


def picture_ordinal(value):
    """Strict native Picture ordinal from a scene binding string, else ``None``.

    Accepts exactly ``<Picture n>`` or ``Picture n`` with one digit ``1..9``.
    ``Subject 7``, ``Picture 12``, ``Picture 0``, lists of Pictures and free text
    are not bindings.
    """
    if not isinstance(value, str):
        return None
    match = _PICTURE.fullmatch(value.strip())
    if match is None:
        return None
    return int(match.group(1) or match.group(2))


@dataclass(frozen=True)
class WallBinding:
    entity_key: str
    label: str
    picture_index: int


def _codes_digest(codes, metadata):
    digest = hashlib.sha256()
    digest.update(b"spatialdirector.spatial_masks/1\0")
    digest.update(json.dumps(metadata, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False).encode("utf-8"))
    if isinstance(codes, np.ndarray):
        if codes.flags.c_contiguous:
            digest.update(memoryview(codes).cast("B"))
        else:
            digest.update(np.ascontiguousarray(codes).tobytes(order="C"))
    return digest.digest()


@dataclass(frozen=True, eq=False, repr=False)
class SpatialMaskPacket:
    codes: np.ndarray = field(repr=False)
    bindings: tuple[WallBinding, ...]
    authored_count: int
    aligned_count: int
    width: int
    height: int
    min_picture_count: int
    active_pictures: tuple[int, ...]
    diagnostics: tuple[str, ...] = ()
    source_key: str = ""
    fps: int = 24
    schema: str = SCHEMA

    def __post_init__(self):
        if isinstance(self.codes, np.ndarray):
            self.codes.flags.writeable = False
        metadata = {
            "schema": self.schema,
            "authored_count": self.authored_count,
            "aligned_count": self.aligned_count,
            "width": self.width,
            "height": self.height,
            "min_picture_count": self.min_picture_count,
            "active_pictures": list(self.active_pictures),
            "diagnostics": list(self.diagnostics),
            "source_key": self.source_key,
            "fps": self.fps,
            "bindings": [
                {"entity_key": item.entity_key, "label": item.label,
                 "picture_index": item.picture_index}
                for item in self.bindings
            ],
            "codes": {
                "shape": list(self.codes.shape) if isinstance(self.codes, np.ndarray) else None,
                "dtype": str(self.codes.dtype) if isinstance(self.codes, np.ndarray) else None,
            },
        }
        object.__setattr__(self, "_digest_bytes", _codes_digest(self.codes, metadata))

    @property
    def digest(self):
        """Stable SHA-256 of the metadata and the complete code array, computed once."""
        return self._digest_bytes.hex()

    @property
    def sha256(self):
        return self.digest

    def summary(self):
        """Short stable description for DEBUG LOG and diagnostics; never the array."""
        shape = tuple(self.codes.shape) if isinstance(self.codes, np.ndarray) else None
        active = ",".join(str(item) for item in self.active_pictures) or "-"
        return (f"{self.schema} codes=uint8{shape} authored={self.authored_count} "
                f"aligned={self.aligned_count} {self.width}x{self.height} fps={self.fps} "
                f"bindings={len(self.bindings)} active={active} "
                f"min_picture_count={self.min_picture_count} sha256={self.digest[:16]}")

    def __repr__(self):
        return f"SpatialMaskPacket({self.summary()})"

    def __hash__(self):
        value = int.from_bytes(self._digest_bytes[:8], "big", signed=True)
        return -2 if value == -1 else value


def build_wall_lut(mesh, ranges, scene_entities):
    """Map raw z-buffer surface IDs of wall parts to native Picture ordinals.

    Returns ``(lut, bindings, min_picture_count, notes)``. ``lut`` is a read-only
    uint8 lookup table indexed directly by the raster ``surface`` buffer (part + 1).
    A wall without a strict native Picture binding is skipped with a note. A wall
    whose Picture is also bound to a character is ambiguous for this pilot and is
    skipped with a note; a Picture shared by a wall and non-character furniture
    stays bound to the wall only (the LUT contains wall parts only). A non-zero
    conflicting assignment for the same raster part raises ``ValueError``.
    """
    parts = getattr(mesh, "parts", np.zeros(0, dtype=np.int32))
    max_id = int(parts.max()) + 1 if parts.size else 0
    lut = np.zeros(max_id + 1, dtype=np.uint8)
    bindings = []
    notes = []

    pictures_by_kind = {}
    all_ordinals = set()
    scene_key_counts = {}
    reported_duplicates = set()
    for entity in scene_entities:
        key = str(getattr(entity, "key", getattr(entity, "id", "")))
        scene_key_counts[key] = scene_key_counts.get(key, 0) + 1
        ordinal = picture_ordinal(getattr(entity, "picture", None))
        if ordinal is not None:
            all_ordinals.add(ordinal)
            pictures_by_kind.setdefault(ordinal, set()).add(getattr(entity, "kind", None))
        if getattr(entity, "kind", None) == "wall" and not getattr(entity, "present", True):
            if key not in reported_duplicates:
                notes.append(f"{key}: wall not present in take, skipped")
                reported_duplicates.add(key)

    range_key_counts = {}
    for entity, _, _ in ranges:
        key = str(entity.key)
        range_key_counts[key] = range_key_counts.get(key, 0) + 1

    for entity, start, end in ranges:
        key = str(entity.key)
        if getattr(entity, "kind", None) != "wall":
            continue
        if not getattr(entity, "present", True):
            if key not in reported_duplicates:
                notes.append(f"{key}: wall not present in take, skipped")
                reported_duplicates.add(key)
            continue
        if scene_key_counts.get(key, 0) > 1 or range_key_counts.get(key, 0) > 1:
            if key not in reported_duplicates:
                notes.append(f"{key}: duplicate entity key, ambiguous wall assignment skipped")
                reported_duplicates.add(key)
            continue
        ordinal = picture_ordinal(getattr(entity, "picture", None))
        if ordinal is None:
            notes.append(f"{key}: no explicit native Picture for wall")
            continue
        if "character" in pictures_by_kind.get(ordinal, set()):
            notes.append(f"{key}: Picture {ordinal} also bound to character, skipped")
            continue
        if end <= start:
            notes.append(f"{key}: no physical surface, skipped")
            continue
        raw_ids = np.unique(parts[start:end]) + 1
        if raw_ids.size == 0:
            notes.append(f"{key}: no physical surface, skipped")
            continue
        if np.any(raw_ids <= 0) or int(raw_ids.max()) >= len(lut):
            raise ValueError("Invalid raster part IDs")
        conflict = (lut[raw_ids] != 0) & (lut[raw_ids] != ordinal)
        if np.any(conflict):
            raise ValueError("Conflicting wall assignments for one raster part")
        lut[raw_ids] = ordinal
        label = getattr(entity, "label", None) or getattr(entity, "name", None) or key
        bindings.append(WallBinding(key, str(label), ordinal))

    lut.flags.writeable = False
    return lut, tuple(bindings), max(all_ordinals, default=0), tuple(notes)


def finalize_packet(codes, bindings, authored_count, aligned_count, width, height,
                    min_picture_count, source_key="", fps=24, diagnostics=()):
    """Validate and freeze the code map into an immutable ``SpatialMaskPacket``."""
    if not isinstance(codes, np.ndarray):
        raise ValueError("Spatial masks: codes must be a numpy array")
    if codes.dtype != np.uint8:
        raise ValueError(f"Spatial masks: codes must be uint8, got {codes.dtype}")
    if codes.ndim != 3:
        raise ValueError(f"Spatial masks: codes must be [M,H,W], got {codes.shape}")
    for name, value in (("authored_count", authored_count), ("aligned_count", aligned_count),
                        ("width", width), ("height", height), ("fps", fps),
                        ("min_picture_count", min_picture_count)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Spatial masks: {name} must be a non-negative integer")
    if authored_count < 1 or aligned_count < authored_count:
        raise ValueError("Spatial masks: counters must satisfy 1 <= authored_count <= aligned_count")
    if (height, width) != tuple(codes.shape[1:]):
        raise ValueError("Spatial masks: width/height do not match the code array")
    if codes.shape[0] != aligned_count:
        raise ValueError("Spatial masks: aligned_count does not match the frame axis")
    if fps != 24:
        raise ValueError(f"Spatial masks: fps must be 24, got {fps}")
    if min_picture_count > MAX_NATIVE_PICTURE:
        raise ValueError(f"Spatial masks: min_picture_count exceeds {MAX_NATIVE_PICTURE} native Pictures")
    if not codes.flags.c_contiguous:
        codes = np.ascontiguousarray(codes, dtype=np.uint8)
    entries = tuple(bindings)
    allowed = {0}
    for item in entries:
        if not isinstance(item, WallBinding):
            raise ValueError("Spatial masks: bindings must contain WallBinding records")
        if isinstance(item.picture_index, bool) or not isinstance(item.picture_index, int) \
                or not 1 <= item.picture_index <= MAX_NATIVE_PICTURE:
            raise ValueError(f"Spatial masks: invalid Picture {item.picture_index!r}")
        allowed.add(item.picture_index)
    if codes.size:
        present = {int(value) for value in np.unique(codes)}
        unexpected = present - allowed
        if unexpected:
            raise ValueError(f"Spatial masks: codes contain unbound Picture(s) {sorted(unexpected)}")
        active_pictures = tuple(sorted(value for value in present if value))
    else:
        active_pictures = ()
    if active_pictures and min_picture_count < max(active_pictures):
        raise ValueError("Spatial masks: min_picture_count is below an active Picture ordinal")
    notes = tuple(str(note) for note in diagnostics)
    if not active_pictures and not notes:
        notes = ("no visible explicit wall Picture in the aligned frames",)
    codes.flags.writeable = False
    return SpatialMaskPacket(
        codes=codes,
        bindings=entries,
        authored_count=authored_count,
        aligned_count=aligned_count,
        width=width,
        height=height,
        min_picture_count=min_picture_count,
        active_pictures=active_pictures,
        diagnostics=notes,
        source_key=str(source_key),
        fps=fps,
        schema=SCHEMA,
    )


def validate_packet(packet):
    """Validate the packet contract before a native H3 binding is applied."""
    if not isinstance(packet, SpatialMaskPacket):
        raise ValueError("Spatial masks: spatial_masks input is not a SpatialMaskPacket")
    if packet.schema != SCHEMA:
        raise ValueError(f"Spatial masks: unsupported schema {packet.schema!r}")
    codes = packet.codes
    if not isinstance(codes, np.ndarray) or codes.dtype != np.uint8 or codes.ndim != 3:
        raise ValueError("Spatial masks: codes must be a [M,H,W] uint8 array")
    for name in ("authored_count", "aligned_count", "width", "height",
                 "min_picture_count", "fps"):
        value = getattr(packet, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Spatial masks: {name} must be a non-negative integer")
    if packet.authored_count < 1 or packet.aligned_count < packet.authored_count:
        raise ValueError("Spatial masks: counters must satisfy 1 <= authored_count <= aligned_count")
    if packet.fps != 24:
        raise ValueError(f"Spatial masks: fps must be 24, got {packet.fps}")
    if packet.width < 1 or packet.height < 1:
        raise ValueError("Spatial masks: width and height must be positive")
    if tuple(codes.shape) != (packet.aligned_count, packet.height, packet.width):
        raise ValueError("Spatial masks: code array shape does not match packet metadata")
    if not isinstance(packet.bindings, tuple):
        raise ValueError("Spatial masks: bindings must be a tuple")
    allowed = set()
    for item in packet.bindings:
        if not isinstance(item, WallBinding):
            raise ValueError("Spatial masks: bindings must contain WallBinding records")
        if not isinstance(item.entity_key, str) or not item.entity_key:
            raise ValueError("Spatial masks: binding entity_key is missing")
        if not isinstance(item.label, str):
            raise ValueError("Spatial masks: binding label must be a string")
        if isinstance(item.picture_index, bool) or not isinstance(item.picture_index, int) \
                or not 1 <= item.picture_index <= MAX_NATIVE_PICTURE:
            raise ValueError(f"Spatial masks: invalid Picture {item.picture_index!r}")
        allowed.add(item.picture_index)
    if not isinstance(packet.diagnostics, tuple) or any(
            not isinstance(note, str) for note in packet.diagnostics):
        raise ValueError("Spatial masks: diagnostics must be a tuple of strings")
    if not isinstance(packet.source_key, str):
        raise ValueError("Spatial masks: source_key must be a string")
    if not isinstance(packet.active_pictures, tuple) or any(
            isinstance(value, bool) or not isinstance(value, int) for value in packet.active_pictures):
        raise ValueError("Spatial masks: active_pictures must be a tuple of integers")
    if list(packet.active_pictures) != sorted(set(packet.active_pictures)):
        raise ValueError("Spatial masks: active_pictures must be sorted and unique")
    if any(not 1 <= value <= MAX_NATIVE_PICTURE for value in packet.active_pictures):
        raise ValueError("Spatial masks: active_pictures contains an unsupported Picture")
    if packet.active_pictures and not set(packet.active_pictures) <= allowed:
        raise ValueError("Spatial masks: active_pictures refers to an unbound Picture")
    if codes.size:
        present = {int(value) for value in np.unique(codes)}
        if present - allowed - {0}:
            raise ValueError("Spatial masks: codes contain an unbound Picture")
        computed_active = tuple(sorted(value for value in present if value))
        if computed_active != packet.active_pictures:
            raise ValueError("Spatial masks: active_pictures disagrees with the code array")
    else:
        if packet.active_pictures:
            raise ValueError("Spatial masks: active_pictures is non-empty for an empty code array")
    if not 0 <= packet.min_picture_count <= MAX_NATIVE_PICTURE:
        raise ValueError("Spatial masks: min_picture_count is outside the supported Picture range")
    if packet.active_pictures and packet.min_picture_count < max(packet.active_pictures):
        raise ValueError("Spatial masks: min_picture_count is below an active Picture ordinal")
    bound_max = max((item.picture_index for item in packet.bindings), default=0)
    if packet.min_picture_count < bound_max:
        raise ValueError("Spatial masks: min_picture_count is below a bound Picture ordinal")
    return True


def packet_summary(packet):
    """Short stable summary string; safe for logs and diagnostics."""
    if not isinstance(packet, SpatialMaskPacket):
        return type(packet).__name__
    return packet.summary()
