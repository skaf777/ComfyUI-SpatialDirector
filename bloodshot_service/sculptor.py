"""The set after photographs: a language model that sees looks at pictures of the place and models the things of the
Blocking Map out of simple parts. The photographs give the form; the map keeps the size, the place and the turn of
everything, so a badly seen picture can spoil the look of a chair but never the staging. Standard library only.

One thing is modelled once: what was made is kept in a folder and used again in every take with the same photographs.
"""

import base64
import hashlib
import json
import math
import random
import struct
import zlib

import scenery
import survey

VERSION = 5
SHAPES = ("box", "cylinder", "ellipsoid", "arc", "frame", "lathe", "outline", "plant")
FRONTS = {"+z": 0, "+x": 90, "-z": 180, "-x": 270}
MAX_THINGS, BATCH, MAX_PARTS, SMALLEST = 20, 5, 14, 0.25
SEGMENTS = 32


# --- what the model is asked ------------------------------------------------------------------------------------------
def schema(ids):
    number, text = {"type": "number"}, {"type": "string"}
    pair = {"type": "array", "items": number, "minItems": 2, "maxItems": 2}
    fields = {"shape": {"type": "string", "enum": list(SHAPES)}, "x": number, "y": number, "z": number, "w": number, "h": number, "d": number,
              "turn": number, "tilt": number, "lean": number, "round": number, "taper": number, "from_deg": number, "to_deg": number,
              "thickness": number, "trunk": number, "open_bottom": {"type": "boolean"}, "axis": {"type": "string", "enum": ["x", "y", "z"]},
              "points": {"type": "array", "items": pair, "maxItems": 24}}
    part = {"type": "object", "properties": fields, "required": ["shape", "x", "y", "z", "w", "h", "d"], "additionalProperties": False}
    thing = {"type": "object", "properties": {
        "id": {"type": "string", "enum": ids}, "seen": {"type": "boolean"}, "look": text, "glass": {"type": "boolean"}, "same_as": {"type": "string", "enum": ["", *ids]},
        "front": {"type": "string", "enum": list(FRONTS)}, "parts": {"type": "array", "items": part, "maxItems": MAX_PARTS}},
        "required": ["id", "seen", "look", "glass", "same_as", "front", "parts"], "additionalProperties": False}
    return {"type": "object", "properties": {"things": {"type": "array", "items": thing, "maxItems": len(ids)}},
            "required": ["things"], "additionalProperties": False}


SYSTEM = """You are a set modeller. You see photographs of one place and a list of the things that stand in it, each with the size of \
its bounding box in metres. Model every thing out of a few simple parts so that its silhouette is recognised at once in plain \
grey clay. Colour, material and small ornament do not exist here; form, curves, openings and proportions are everything.

THE BOX OF A THING
Coordinates inside the box are fractions from 0 to 1. x runs from left to right as seen by somebody who stands in front of the thing and
looks at it, y from the bottom to the top, z from the back (0) to the front (1). x, y, z are the CENTRE of a part, w, h, d its width (x),
height (y) and depth (z) as fractions of the box. Everything stays between 0 and 1 and the parts together fill the box.

PARTS
- box: round 0 is sharp, 1 is a soft pillow; taper is the size of the top relative to the bottom, 1 is straight.
- cylinder: round or oval; axis y stands, x and z lie; taper as above.
- ellipsoid: a ball or an egg.
- arc: a curved wall seen from above, for round sofas, curved backs, planters, railings, bars. from_deg to to_deg go around the centre:
  0 is the front, 90 the right, 180 the back, 270 the left. A round sofa open to the front has a back from 70 to 290.
  thickness is the share of the radius, taper above 1 leans the wall outwards.
- frame: an upright wall with an opening, for windows, portals and arches. thickness is the border as a share of the smaller side, round
  curves the corners, open_bottom true makes it an arch one can walk through.
- lathe: a turned body, for vases, lamps, table feet; points are [radius, height] from the bottom to the top, both 0 to 1.
- outline: a flat silhouette cut from a board; points are its corners [across, up] in order around it, 0 to 1. axis z shows it to
  the front, x to the side, y from above. For curved ribs, canopies, stairs, irregular slabs.
- plant: a bush, palm or tree of arching leaves that fills its part; round 0 is feathery palm leaves, 1 broad ones. trunk is the share of its height that
  is bare stem, 0 for what leaves from the ground, 0.3 to 0.6 for palms and trees. Put the pot under it.
- turn, tilt and lean turn a part in degrees about the vertical, the left-right and the front-back axis. Leave out what you do not need.

RULES
- seen: false when no photograph shows the thing or anything that is clearly the same kind of thing; then parts is [].
- look: the form in a few words, first, before the parts.
- same_as: the id of a listed thing of the same form; then parts is []. Otherwise "".
- front: which side of the box is the front of the thing in the room. Keep +z unless photographs and plan clearly show another side.
- 3 to 10 parts for most things. One single box is an answer only for plain walls, floors and slabs, never for furniture, plants or machines.
- glass: true for what one looks through: glass railings, glass walls, sliding doors, windows, also when no photograph shows them. Model only
  their frame: posts, rails, borders. Never a closed board.
- A thing that lies under "seen in the photographs" was found there; its size is an estimate, its look is described. Model it after the photograph.

Answer with JSON only."""


def _size(prop):
    return [2 * half for half in prop["half"]]


def _line(prop):
    w, h, d = _size(prop)
    turn = math.radians(prop["yaw"])
    return (f"- id {prop['id']}: {prop['name']}, {'wall' if prop['kind'] == 'wall' else 'thing'}, width {w:.2f}, height {h:.2f}, depth {d:.2f}; stands at x "
            f"{prop['center'][0]:.1f}, z {prop['center'][2]:.1f}, bottom {prop['center'][1] - h / 2:.2f} above the floor, its +z side looks toward x "
            f"{math.sin(turn):+.1f}, z {math.cos(turn):+.1f}" + (f"; {prop['about'][:200]}" if prop.get("about") else ""))


def _pictures(images):
    return [{"type": "image_url", "image_url": {"url": f"data:image/{kind};base64,{data}"}} for kind, data in images]


def signature(prop):
    """Things of one name and one size are one model, whatever the take calls them."""
    return prop.get("form") or f"{prop['name']}|" + "x".join(f"{value:.2f}" for value in _size(prop))


# --- parts to triangles -----------------------------------------------------------------------------------------------
def _num(part, name, usual, low, high):
    value = part.get(name, usual)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        value = usual
    return min(high, max(low, float(value)))


def _loft(rings, closed=True):
    """Skin over rings of equal length, with flat ends."""
    count, points, triangles = len(rings[0]), [p for ring in rings for p in ring], []
    for k in range(len(rings) - 1):
        for n in range(count):
            a, b = k * count + n, k * count + (n + 1) % count
            triangles += [[a, b, b + count], [a, b + count, a + count]]
    if closed:
        for ring, flip in ((0, True), (len(rings) - 1, False)):
            centre = len(points)
            points.append([sum(p[k] for p in rings[ring]) / count for k in range(3)])
            for n in range(count):
                a, b = ring * count + n, ring * count + (n + 1) % count
                triangles.append([centre, b, a] if flip else [centre, a, b])
    return points, triangles


def _rounded(hx, hz, r):
    """A level rectangle with round corners."""
    if r < 1e-4:
        return [[-hx, -hz], [-hx, hz], [hx, hz], [hx, -hz]]
    result = []
    for cx, cz, start in ((-hx + r, -hz + r, 180), (-hx + r, hz - r, 90), (hx - r, hz - r, 0), (hx - r, -hz + r, -90)):
        for k in range(7):
            a = math.radians(start + 90 - 15 * k)
            result.append([cx + r * math.cos(a), cz + r * math.sin(a)])
    return result


def _box(hx, hy, hz, part):
    soft, taper = _num(part, "round", 0, 0, 1), _num(part, "taper", 1, 0.05, 2)
    edge = soft * 0.55 * min(hx, hy, hz)
    # The corners stay rounder than the bevel is wide, so the rings never fold.
    plan = min(0.98 * min(hx, hz), max(1.3 * edge, soft * 0.9 * min(hx, hz)))
    levels = [(-hy, 0.0), (hy, 0.0)] if edge < 1e-4 else (
        [(-hy + edge * (1 - math.sin(a)), edge * (1 - math.cos(a))) for a in (math.pi / 2, math.pi / 3, math.pi / 6, 0)]
        + [(hy - edge * (1 - math.sin(a)), edge * (1 - math.cos(a))) for a in (0, math.pi / 6, math.pi / 3, math.pi / 2)])
    rings = []
    for y, inset in levels:
        k = 1 + (taper - 1) * (y + hy) / (2 * hy)
        a, b = max(hx - inset, 1e-3) * k, max(hz - inset, 1e-3) * k
        rings.append([[x, y, z] for x, z in _rounded(a, b, min((plan - inset) * k, 0.98 * min(a, b)) if plan > 1e-4 else 0)])
    return _loft(rings)


def _turned(hx, hy, hz, rows):
    circle = [(math.sin(2 * math.pi * n / SEGMENTS), math.cos(2 * math.pi * n / SEGMENTS)) for n in range(SEGMENTS)]
    return _loft([[[s * hx * max(r, 0.03), y * hy, c * hz * max(r, 0.03)] for s, c in circle] for r, y in rows])


def _cylinder(hx, hy, hz, part):
    axis, taper = part.get("axis", "y"), _num(part, "taper", 1, 0.02, 2)
    sizes = {"x": (hy, hx, hz), "z": (hx, hz, hy)}.get(axis, (hx, hy, hz))
    points, triangles = _turned(*sizes, [(1, -1), (taper, 1)])
    if axis == "x":
        points = [[y, -x, z] for x, y, z in points]
    elif axis == "z":
        points = [[x, -z, y] for x, y, z in points]
    return points, triangles


def _ellipsoid(hx, hy, hz, part):
    return _turned(hx, hy, hz, [(math.sin(math.pi * k / 12), -math.cos(math.pi * k / 12)) for k in range(13)])


def _lathe(hx, hy, hz, part):
    rows = [(min(1, max(0, float(r))), min(1, max(0, float(y))) * 2 - 1) for r, y in part.get("points") or []]
    if len(rows) < 2:
        raise ValueError("lathe needs points")
    return _turned(hx, hy, hz, sorted(rows, key=lambda row: row[1]))


def _arc(hx, hy, hz, part):
    start, end = _num(part, "from_deg", 90, -360, 720), _num(part, "to_deg", 270, -360, 720)
    if end <= start:
        end += 360
    end, thick = min(end, start + 360), _num(part, "thickness", 0.25, 0.02, 0.98)
    taper, soft = _num(part, "taper", 1, 0.3, 2), _num(part, "round", 0.3, 0, 1)
    steps = max(3, math.ceil((end - start) / 11))
    top = soft * min(hy, 0.5 * thick * min(hx, hz))
    section = [(1 - thick, -hy), (1, -hy), (1, hy - top), (1 - 0.3 * thick * (top > 0), hy), (1 - 0.7 * thick * (top > 0) - thick * (top <= 0), hy), (1 - thick, hy - top)]
    rings = []
    for k in range(steps + 1):
        a = math.radians(start + (end - start) * k / steps)
        rings.append([[math.sin(a) * hx * r * (1 + (taper - 1) * (y + hy) / (2 * hy)), y, math.cos(a) * hz * r * (1 + (taper - 1) * (y + hy) / (2 * hy))] for r, y in section])
    return _loft(rings)


def _gate(hx, low, high, r):
    """The line of an arch from its left foot over the top to its right foot."""
    r = min(r, hx, high - low)
    left = [[-hx + r - r * math.cos(math.pi / 2 * k / 8), high - r + r * math.sin(math.pi / 2 * k / 8)] for k in range(9)]
    return [[-hx, low], *left, *[[-x, y] for x, y in reversed(left)], [hx, low]]


def _frame(hx, hy, hz, part):
    border, soft = _num(part, "thickness", 0.15, 0.02, 0.9) * min(hx, hy), _num(part, "round", 0, 0, 1)
    gate = part.get("open_bottom") is True
    outer = _gate(hx, -hy, hy, soft * min(hx, hy))
    inner = _gate(hx - border, -hy if gate else -hy + border, hy - border, soft * min(hx, hy) * 0.95)
    rings = [[[a[0], a[1], -hz], [b[0], b[1], -hz], [b[0], b[1], hz], [a[0], a[1], hz]] for a, b in zip(outer, inner)]
    points, triangles = _loft(rings)
    if not gate:
        more, extra = _box(hx, border / 2, hz, {})
        triangles += [[n + len(points) for n in t] for t in extra]
        points += [[x, y - hy + border / 2, z] for x, y, z in more]
    return points, triangles


def _ears(outline):
    """Triangles of a simple polygon that runs counter-clockwise."""
    left, triangles = list(range(len(outline))), []
    cross = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    while len(left) > 3:
        for k in range(len(left)):
            i, j, m = left[k - 1], left[k], left[(k + 1) % len(left)]
            a, b, c = outline[i], outline[j], outline[m]
            if cross(a, b, c) <= 1e-12:
                continue
            if any(cross(a, b, outline[n]) >= 0 and cross(b, c, outline[n]) >= 0 and cross(c, a, outline[n]) >= 0 for n in left if n not in (i, j, m)):
                continue
            triangles.append([i, j, m])
            left.pop(k)
            break
        else:
            raise ValueError("the outline crosses itself")
    return triangles + [left]


def _outline(hx, hy, hz, part):
    shape = []
    for a, b in part.get("points") or []:
        point = [min(1, max(0, float(a))) * 2 - 1, min(1, max(0, float(b))) * 2 - 1]
        if not shape or math.dist(point, shape[-1]) > 1e-3:
            shape.append(point)
    if len(shape) > 2 and math.dist(shape[0], shape[-1]) < 1e-3:
        shape.pop()
    area = sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(shape, shape[1:] + shape[:1]))
    if len(shape) < 3 or abs(area) < 1e-3:
        raise ValueError("outline needs at least three corners")
    shape = shape if area > 0 else shape[::-1]
    faces, count = _ears(shape), len(shape)
    place = {"x": lambda a, b, c: [c * hx, b * hy, a * hz], "y": lambda a, b, c: [a * hx, c * hy, b * hz]}.get(part.get("axis"), lambda a, b, c: [a * hx, b * hy, c * hz])
    points = [place(a, b, side) for side in (-1, 1) for a, b in shape]
    triangles = [[a, c, b] for a, b, c in faces] + [[a + count, b + count, c + count] for a, b, c in faces]
    for n in range(count):
        m = (n + 1) % count
        triangles += [[n, m, m + count], [n, m + count, n + count]]
    return points, triangles


def _plant(hx, hy, hz, part):
    """Leaves that rise from one root and bow under their weight, on a bare stem if it has one; both sides are drawn, for a leaf has no inside."""
    broad, stem, chance = _num(part, "round", 0.5, 0, 1), _num(part, "trunk", 0, 0, 0.8), random.Random(7)
    count, steps, leaves = 20 if broad < 0.5 else 16, 8, []
    for k in range(count):
        a, share = 2 * math.pi * (k * 0.382 % 1), k / (count - 1)   # the inner leaves stand, the outer ones hang
        climb, bow, length = math.radians(84 - 62 * share), math.radians(70 + 55 * chance.random()), 0.8 + 0.3 * chance.random()
        out, up, rows = 0.03, 0.0, []
        for s in range(steps + 1):
            x = s / steps
            w = (0.07 + 0.15 * broad) * math.sin(math.pi * min(0.97, 0.1 + 0.9 * x)) ** 0.7
            if broad < 0.35 and s % 2:
                w *= 0.45   # feathered edge
            rows.append((out, up, w))
            out, up = out + length / steps * math.cos(climb - bow * x), up + length / steps * math.sin(climb - bow * x)
        leaves.append((a, rows))
    low = min(up - w for _, rows in leaves for _, up, w in rows)
    high, wide = max(up for _, rows in leaves for _, up, _ in rows), max(out for _, rows in leaves for out, _, _ in rows)
    foot = -hy + 2 * hy * max(0.0, stem - 0.1)   # the crown hangs over the top of the stem
    points, triangles = [], []
    for a, rows in leaves:
        first = len(points)
        for out, up, w in rows:
            for sign in (-1, 1):
                points.append([(math.sin(a) * out + sign * math.cos(a) * w) * hx / (wide + 0.02), foot + (hy - foot) * (up - low) / (high - low), (math.cos(a) * out - sign * math.sin(a) * w) * hz / (wide + 0.02)])
        for s in range(steps):
            p = first + 2 * s
            for t in ([p, p + 1, p + 3], [p, p + 3, p + 2]):
                triangles += [t, t[::-1]]
    if stem > 0.05:
        root, top = len(points), foot + (hy - foot) * -low / (high - low)
        for y, r in ((-hy, 0.09), (top, 0.055)):
            points += [[r * min(hx, hz) * math.cos(math.pi * n / 3), y, r * min(hx, hz) * math.sin(math.pi * n / 3)] for n in range(6)]
        for n in range(6):
            a, b = root + n, root + (n + 1) % 6
            triangles += [[a, b + 6, b], [a, a + 6, b + 6], [a, b, b + 6], [a, b + 6, a + 6]]
    return points, triangles


MAKERS = {"box": _box, "cylinder": _cylinder, "ellipsoid": _ellipsoid, "lathe": _lathe, "arc": _arc, "frame": _frame, "outline": _outline, "plant": _plant}


def _volume(points, triangles):
    total = 0.0
    for a, b, c in triangles:
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = points[a], points[b], points[c]
        total += ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)
    return total


def build(parts, size):
    """Triangles of a thing in metres about the centre of its box, wound outwards and stretched to fill the box exactly."""
    points, triangles = [], []
    for part in parts[:MAX_PARTS]:
        half = [max(0.004, _num(part, name, 1, 0.002, 1.2) * whole / 2) for name, whole in zip("whd", size)]
        mesh, faces = MAKERS[part["shape"]](*half, part)
        if part["shape"] != "plant" and _volume(mesh, faces) < 0:
            faces = [[a, c, b] for a, b, c in faces]
        ty, tx, tz = (math.radians(_num(part, name, 0, -360, 360)) for name in ("turn", "tilt", "lean"))
        place = [(_num(part, name, 0.5, 0, 1) - 0.5) * whole for name, whole in zip("xyz", size)]
        first = len(points)
        for x, y, z in mesh:
            x, y = x * math.cos(tz) + y * math.sin(tz), y * math.cos(tz) - x * math.sin(tz)
            y, z = y * math.cos(tx) - z * math.sin(tx), z * math.cos(tx) + y * math.sin(tx)
            x, z = x * math.cos(ty) + z * math.sin(ty), z * math.cos(ty) - x * math.sin(ty)
            points.append([x + place[0], y + place[1], z + place[2]])
        triangles += [[n + first for n in face] for face in faces]
    if not points:
        raise ValueError("no parts")
    low, high = ([f(p[k] for p in points) for k in range(3)] for f in (min, max))
    if any(b - a < 0.2 * whole for a, b, whole in zip(low, high, size)):
        raise ValueError("the parts fill only a small piece of the box")
    return [[((p[k] - low[k]) / (high[k] - low[k]) - 0.5) * size[k] for k in range(3)] for p in points], triangles


def glazing(size):
    """A glass wall or railing without its glass: rails, and posts about every metre and a half."""
    flat = size[0] >= size[2]
    length = max(size[0], size[2])
    count = 2 * round(length / 3.2) + 1   # an odd number of panes keeps a post out of the middle
    thin, low = min(1.0, 0.05 / length), min(0.3, 0.06 / size[1])
    bar = lambda at, y, share, high: {"shape": "box", "x": at if flat else 0.5, "y": y, "z": 0.5 if flat else at, "w": share if flat else 1, "h": high, "d": 1 if flat else share}
    posts = [bar(thin / 2 + (1 - thin) * k / count, 0.5, thin, 1) for k in range(count + 1)]
    return [bar(0.5, 1 - low / 2, 1, low), bar(0.5, low / 2, 1, low), *posts]


def checked(thing):
    """The usable part of an answer about one thing, or None."""
    parts = [part for part in thing.get("parts") or [] if isinstance(part, dict) and part.get("shape") in MAKERS]
    glass = thing.get("glass") is True
    if glass:
        return {"look": "", "front": "+z", "glass": True, "parts": []}   # a model paints the pane as a board; `glazing` is a frame that fits
    if thing.get("seen") is False or not parts:
        return None
    try:
        build(parts, [1.0, 1.0, 1.0])
    except (ValueError, TypeError, IndexError, ZeroDivisionError):
        return None
    return {"look": str(thing.get("look") or "")[:200], "front": thing.get("front") if thing.get("front") in FRONTS else "+z", "glass": False, "parts": parts[:MAX_PARTS]}


def _fitted(model, prop):
    """(parts, size they are built in, turn of that box) of a model for one thing."""
    size, side = _size(prop), FRONTS[model["front"]]
    return model["parts"] or glazing(size), [size[2], size[1], size[0]] if side % 180 else size, prop["yaw"] + side


def solids_of(model, prop):
    """Upright boxes around the parts, for cameras and feet: the thing is not one closed block."""
    parts, size, yaw = _fitted(model, prop)
    c, s, result = math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), []
    for part in parts:
        x, y, z = ((_num(part, name, 0.5, 0, 1) - 0.5) * whole for name, whole in zip("xyz", size))
        w, h, d = (_num(part, name, 1, 0.01, 1.2) * whole for name, whole in zip("whd", size))
        rows = [(x, y, z, w, h, d)]
        if part["shape"] == "plant":
            rows = [(x, y, z, w * 0.5, h * 0.7, d * 0.5)]
        elif part["shape"] == "frame":
            border = _num(part, "thickness", 0.15, 0.02, 0.9) * min(w, h) / 2
            rows = [(x - w / 2 + border / 2, y, z, border, h, d), (x + w / 2 - border / 2, y, z, border, h, d), (x, y + h / 2 - border / 2, z, w, border, d)]
        for a, b, e, w, h, d in rows:
            result.append({"shape": "box", "yaw": yaw, "half": [w / 2, h / 2, d / 2],
                           "center": [prop["center"][0] + a * c + e * s, prop["center"][1] + b, prop["center"][2] - a * s + e * c]})
    return result


def mesh_of(model, prop):
    """The model as a mesh of the scene, in place of the plain primitive of the map."""
    parts, size, yaw = _fitted(model, prop)
    points, triangles = build(parts, size)
    turn, c = math.radians(yaw), prop["center"]
    return {"v": [[round(c[0] + x * math.cos(turn) + z * math.sin(turn), 4), round(c[1] + y, 4), round(c[2] - x * math.sin(turn) + z * math.cos(turn), 4)]
                  for x, y, z in points], "t": triangles}


# --- looking at the result --------------------------------------------------------------------------------------------
def png(pixels, width, height):
    """A grey PNG of raw bytes."""
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = b"".join(b"\0" + pixels[y * width:(y + 1) * width] for y in range(height))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b"")


REVIEW = """The last picture shows your clay models from the front at an angle, in this order from left to right: {order}.
Compare each with the photographs as a sculptor does: overall silhouette first, then curves and openings, then proportions. Send the JSON
again with only those things that you correct, each complete with all its parts. When all are right, things is []."""


# --- the whole job ----------------------------------------------------------------------------------------------------
def chosen(props):
    """The things worth modelling, the largest first. A wall with doors and windows is already more than a plain shape."""
    big = [prop for prop in props if not prop.get("carved") and sorted(prop["half"])[2] * 2 >= SMALLEST and sorted(prop["half"])[1] * 2 >= 0.1]
    return sorted(big, key=lambda prop: -prop["half"][0] * prop["half"][1] * prop["half"][2] - sorted(prop["half"])[2])[:MAX_THINGS]


def picture_size(kind, data):
    """Width and height of a JPEG or PNG in base64."""
    raw = base64.b64decode(data)
    if raw[:4] == b"\x89PNG":
        return struct.unpack(">II", raw[16:24])
    at = 2
    while at + 9 < len(raw) and raw[at] == 0xFF:
        mark, length = raw[at + 1], struct.unpack(">H", raw[at + 2:at + 4])[0]
        if 0xC0 <= mark <= 0xCF and mark not in (0xC4, 0xC8, 0xCC):
            high, wide = struct.unpack(">HH", raw[at + 5:at + 9])
            return wide, high
        at += 2 + length
    raise ValueError("not a picture")


def _ask(ask, messages, batch, log):
    """One answer as {id: model}, and its text."""
    try:
        answer = ask(messages, schema([prop["id"] for prop in batch]))
        log(f"set: {answer}")
        data = json.loads(answer[answer.index("{"):answer.rindex("}") + 1])
    except ValueError:
        return {}, ""
    things = {t["id"]: t for t in data.get("things") or [] if isinstance(t, dict) and isinstance(t.get("id"), str)}
    models = {key: checked(thing) for key, thing in things.items()}
    for key, thing in things.items():
        if models[key] is None and models.get(thing.get("same_as")):
            models[key] = dict(models[thing["same_as"]], front=thing.get("front") if thing.get("front") in FRONTS else "+z")
    return models, answer


def objects(take):
    """Chairs, vehicles, machines: things that the scene keeps among its characters."""
    return [actor for actor in take["actors"] if not actor["human"] and not actor.get("held_by")]


def _plan_key(take):
    """The standing set of the map; the people change from take to take, the place does not."""
    rows = sorted([prop["name"], *(round(v, 1) for v in (*prop["center"], *prop["half"]))] for prop in take["props"] + objects(take))
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16]


def _extras(take, images, kept, ask, log, notes):
    """What the photographs add to the map, as props; kept with the photographs for the next takes."""
    plan = _plan_key(take)
    if kept.get("plan") != plan:
        found = survey.survey(take, images, [picture_size(*photo) for photo in images], ask, log)
        for number in found["lost"]:
            notes.append(f"фото {number}: не нашёл, откуда снято, новых предметов с него нет")
        kept["tall"], kept["gone"] = found["tall"], found["gone"]
        single = [prop for prop in found["extras"] if prop["far"] or prop["overhead"] or prop.get("at") not in kept["gone"]
                  and not any(survey.overlap(prop, row) > 0.5 and prop["half"][1] < 1.3 * row["half"][1] for row in found["rows"])]
        kept["extras"], kept["plan"] = found["rows"] + single, plan
        for number, prop in enumerate(kept["extras"]):
            prop["id"] = f"photo_{number + 1}"
    take["props"] = [prop for prop in take["props"] if prop["id"] not in kept["gone"]]
    for prop in take["props"] + objects(take):   # as high as the photographs show it, on the same spot
        if prop["id"] in kept["tall"]:
            low, high = kept["tall"][prop["id"]]
            prop["half"], prop["center"] = [prop["half"][0], (high - low) / 2, prop["half"][2]], [prop["center"][0], (low + high) / 2, prop["center"][2]]
    people = {actor["id"]: actor for actor in take["actors"]}
    result = []
    for prop in json.loads(json.dumps(kept["extras"])):
        seat = people.get(prop.get("seat"))
        if seat:   # a chair goes where its person sits in this take
            prop["center"][0], prop["center"][2], prop["yaw"] = seat["center"][0], seat["center"][2], seat["yaw"]
        result.append(prop)
    return result


def _put(prop, model, actors):
    """Give a thing its modelled form, and to what the photographs added also a body."""
    if "human" in prop:   # one of the characters: its mesh moves with it, in the axes minus right, up, minus forward
        mesh = mesh_of(model, prop)
        away = [[p[k] - prop["center"][k] for k in range(3)] for p in mesh["v"]]
        axes = [-v for v in prop["right"]], prop["up"], [-v for v in prop["forward"]]
        prop["solids"], prop["glass"] = solids_of(model, prop), model.get("glass", False)
        prop["mesh"], prop["sculpted"] = {"v": [[round(sum(a * b for a, b in zip(p, axis)), 4) for axis in axes] for p in away], "t": mesh["t"]}, True
        return
    prop["mesh"], prop["sculpted"] = mesh_of(model, prop), True
    prop["clear"], prop["glass"] = bool(prop.get("clear") or model.get("glass")), model.get("glass", False)
    if prop.get("photo"):
        points = prop["mesh"]["v"]
        prop["low"], prop["high"] = ([f(p[k] for p in points) for k in range(3)] for f in (min, max))
        prop["solids"] = [] if prop["far"] or prop.get("seat") else solids_of(model, prop)
        _free(prop, actors)


def _free(prop, actors):
    """What somebody of this take stands in does not hold him."""
    if any(survey.overlap(dict(actor, yaw=actor["yaw"]), solid) > 0 for actor in actors for solid in prop["solids"]):
        prop["solids"] = []


def dress(take, images, seed, folder, ask, show, log):
    """Replace the plain primitives of the take by models after the photographs and add what the map lacks.

    `ask(messages, schema)` returns the text of the language model, `show(meshes)` a PNG of meshes side by side as base64."""
    key = hashlib.sha256(json.dumps([VERSION, seed, images]).encode()).hexdigest()[:24]
    store, notes = folder / f"{key}.json", []
    try:
        kept = json.loads(store.read_text())
    except (OSError, ValueError):
        kept = {"models": {}, "extras": [], "plan": "", "tall": {}, "gone": []}

    def save():
        folder.mkdir(parents=True, exist_ok=True)
        store.write_text(json.dumps(kept, ensure_ascii=False))

    extras = _extras(take, images, kept, ask, log, notes)
    save()
    models, mine, fresh = kept["models"], chosen(take["props"] + objects(take)), 0
    rows = [prop for prop in extras if prop.get("row")]
    pieces = {row["id"]: scenery.kinds(row) for row in rows}
    wanted = mine + [prop for prop in extras if not prop.get("row") and not prop.get("sculpted")]
    new = list({signature(prop): prop for prop in wanted + sum(pieces.values(), []) if signature(prop) not in models}.values())
    for start in range(0, len(new), BATCH):
        batch = new[start:start + BATCH]
        order = "PLAN OF THE PLACE\n" + "\n".join(map(_line, mine))
        if extras:
            order += "\n\nSEEN IN THE PHOTOGRAPHS\n" + "\n".join(_line(prop) for prop in extras if not prop["far"])
        order += "\n\nMODEL THESE NOW\n" + "\n".join(map(_line, batch))
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": [*_pictures(images), {"type": "text", "text": order}]}]
        found, answer = _ask(ask, messages, batch, log)
        ready = [prop for prop in batch if found.get(prop["id"])]
        if ready:
            picture = show([build(*_fitted(found[prop["id"]], prop)[:2]) for prop in ready])
            review = REVIEW.format(order=", ".join(prop["id"] for prop in ready))
            better, _ = _ask(ask, [*messages, {"role": "assistant", "content": answer},
                                   {"role": "user", "content": [*_pictures([["png", picture]]), {"type": "text", "text": review}]}], batch, log)
            found.update({name: model for name, model in better.items() if model})
        if answer:
            for prop in batch:
                models[signature(prop)] = found.get(prop["id"])
                fresh += bool(found.get(prop["id"]))
            save()
    done = added = 0
    for prop in wanted:
        model = models.get(signature(prop))
        if model:
            _put(prop, model, take["actors"])
            done, added = done + (not prop.get("photo")), added + bool(prop.get("photo"))
    for row in rows:
        scenery.spare(row, take["actors"])
        if scenery.assemble(row, [models.get(signature(piece)) for piece in pieces[row["id"]]], build):
            _free(row, take["actors"])
    added += sum(1 for prop in extras if prop.get("sculpted") and (prop.get("row") or prop["far"]))
    take["props"] += [prop for prop in extras if prop.get("sculpted")]
    notes.insert(0, f"декорация по фото: вылеплено {done} из {len(mine)} предметов карты" + ("" if fresh else ", взято из прошлого раза" if done else ""))
    if added:
        notes.insert(1, f"добавлено с фото {added}: " + ", ".join(prop["name"] for prop in extras if prop.get("sculpted")))
    return notes
