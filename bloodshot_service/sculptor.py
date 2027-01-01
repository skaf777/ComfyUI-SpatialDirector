"""The set after photographs: a language model that sees looks at pictures of the place and models the things of the
Blocking Map out of simple parts. The photographs give the form; the map keeps the size, the place and the turn of
everything, so a badly seen picture can spoil the look of a chair but never the staging. Standard library only.

One thing is modelled once: what was made is kept in a folder and used again in every take with the same photographs.
"""

import hashlib
import json
import math
import random
import struct
import zlib

VERSION = 1
SHAPES = ("box", "cylinder", "ellipsoid", "arc", "frame", "lathe", "outline", "plant")
FRONTS = {"+z": 0, "+x": 90, "-z": 180, "-x": 270}
MAX_THINGS, BATCH, MAX_PARTS, SMALLEST = 30, 5, 14, 0.25
SEGMENTS = 32


# --- what the model is asked ------------------------------------------------------------------------------------------
def schema(ids):
    number, text = {"type": "number"}, {"type": "string"}
    pair = {"type": "array", "items": number, "minItems": 2, "maxItems": 2}
    fields = {"shape": {"type": "string", "enum": list(SHAPES)}, "x": number, "y": number, "z": number, "w": number, "h": number, "d": number,
              "turn": number, "tilt": number, "lean": number, "round": number, "taper": number, "from_deg": number, "to_deg": number,
              "thickness": number, "open_bottom": {"type": "boolean"}, "axis": {"type": "string", "enum": ["x", "y", "z"]},
              "points": {"type": "array", "items": pair, "maxItems": 24}}
    part = {"type": "object", "properties": fields, "required": ["shape", "x", "y", "z", "w", "h", "d"], "additionalProperties": False}
    thing = {"type": "object", "properties": {
        "id": {"type": "string", "enum": ids}, "seen": {"type": "boolean"}, "look": text, "same_as": {"type": "string", "enum": ["", *ids]},
        "front": {"type": "string", "enum": list(FRONTS)}, "parts": {"type": "array", "items": part, "maxItems": MAX_PARTS}},
        "required": ["id", "seen", "look", "same_as", "front", "parts"], "additionalProperties": False}
    return {"type": "object", "properties": {"things": {"type": "array", "items": thing, "minItems": 1, "maxItems": len(ids)},
                                              "missing": {"type": "array", "items": text, "maxItems": 8}},
            "required": ["things", "missing"], "additionalProperties": False}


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
- plant: a bush or palm of arching leaves that fills its part; round 0 is narrow palm leaves, 1 broad ones. Put the pot under it.
- turn, tilt and lean turn a part in degrees about the vertical, the left-right and the front-back axis. Leave out what you do not need.

RULES
- seen: false when no photograph shows the thing or anything that is clearly the same kind of thing; then parts is [].
- look: the form in a few words, first, before the parts.
- same_as: the id of a listed thing of the same form; then parts is []. Otherwise "".
- front: which side of the box is the front of the thing in the room. Keep +z unless photographs and plan clearly show another side.
- 2 to 8 parts for most things. Walls and floors with nothing special about them: one box.
- Glass is not modelled: only its frame.
- missing: large things that the photographs show and the list does not have, in Russian, a few words each. Otherwise [].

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
    return f"{prop['name']}|" + "x".join(f"{value:.2f}" for value in _size(prop))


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
    edge = soft * 0.9 * min(hx, hy, hz)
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
    """Arching leaves from one root; both sides are drawn, for a leaf has no inside."""
    broad, chance, points, triangles = _num(part, "round", 0.5, 0, 1), random.Random(7), [], []
    count = 16 if broad < 0.5 else 12
    for k in range(count):
        a, reach = 2 * math.pi * (k * 0.382 % 1), 0.55 + 0.45 * chance.random()
        rise, drop = 1.9 * (0.75 + 0.35 * chance.random()), 0.5 + 0.5 * chance.random() * (k % 3)
        width, first = (0.10 + 0.22 * broad) * min(hx, hz, hy), len(points)
        side = math.cos(a), -math.sin(a)
        for s in range(6):
            x = s / 5
            w = width * math.sin(math.pi * min(0.97, 0.12 + 0.88 * x)) ** 0.8
            out, up = reach * (x + 0.25 * x * (1 - x)), -1 + rise * (x - 0.62 * drop * x ** 3)
            for sign in (-1, 1):
                points.append([math.sin(a) * out * hx + sign * side[0] * w, min(1, up) * hy, math.cos(a) * out * hz + sign * side[1] * w])
        for s in range(5):
            p = first + 2 * s
            for t in ([p, p + 1, p + 3], [p, p + 3, p + 2]):
                triangles += [t, t[::-1]]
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
        half = [max(0.004, _num(part, name, 1, 0.01, 1.2) * whole / 2) for name, whole in zip("whd", size)]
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


def checked(thing):
    """The usable part of an answer about one thing: {"look", "front", "parts"} or None."""
    parts = [part for part in thing.get("parts") or [] if isinstance(part, dict) and part.get("shape") in MAKERS]
    if thing.get("seen") is False or not parts:
        return None
    try:
        build(parts, [1.0, 1.0, 1.0])
    except (ValueError, TypeError, IndexError, ZeroDivisionError):
        return None
    return {"look": str(thing.get("look") or "")[:200], "front": thing.get("front") if thing.get("front") in FRONTS else "+z", "parts": parts[:MAX_PARTS]}


def mesh_of(model, prop):
    """The model as a mesh of the scene, in place of the plain primitive of the map."""
    size, side = _size(prop), FRONTS[model["front"]]
    points, triangles = build(model["parts"], [size[2], size[1], size[0]] if side % 180 else size)
    turn, c = math.radians(prop["yaw"] + side), prop["center"]
    return {"v": [[round(c[0] + x * math.cos(turn) + z * math.sin(turn), 4), round(c[1] + y, 4), round(c[2] - x * math.sin(turn) + z * math.cos(turn), 4)]
                  for x, y, z in points], "t": triangles}


# --- looking at the result --------------------------------------------------------------------------------------------
def png(pixels, width, height):
    """A grey PNG of raw bytes."""
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = b"".join(b"\0" + pixels[y * width:(y + 1) * width] for y in range(height))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b"")


REVIEW = """The last picture shows your clay models from the front at an angle, in this order from left to right: {order}.
Compare each with the photographs as a sculptor does: overall silhouette first, then curves and openings, then proportions. Correct what
a viewer would notice and send the complete JSON again for all of them, including those that are already right."""


# --- the whole job ----------------------------------------------------------------------------------------------------
def chosen(props):
    """The things worth modelling, the largest first."""
    big = [prop for prop in props if sorted(prop["half"])[2] * 2 >= SMALLEST and sorted(prop["half"])[1] * 2 >= 0.1]
    return sorted(big, key=lambda prop: -prop["half"][0] * prop["half"][1] * prop["half"][2] - sorted(prop["half"])[2])[:MAX_THINGS]


def _ask(ask, messages, batch, log):
    """One answer as {id: model}, and what the map lacks."""
    try:
        answer = ask(messages, schema([prop["id"] for prop in batch]))
        log(f"set: {answer}")
        data = json.loads(answer[answer.index("{"):answer.rindex("}") + 1])
    except ValueError:
        return {}, [], ""
    things = {t["id"]: t for t in data.get("things") or [] if isinstance(t, dict) and isinstance(t.get("id"), str)}
    models = {key: checked(thing) for key, thing in things.items()}
    for key, thing in things.items():
        if models[key] is None and models.get(thing.get("same_as")):
            models[key] = dict(models[thing["same_as"]], front=thing.get("front") if thing.get("front") in FRONTS else "+z")
    missing = data.get("missing")
    return models, [str(item)[:80] for item in missing if item][:8] if isinstance(missing, list) else [], answer


def dress(take, images, seed, folder, ask, show, log):
    """Replace the plain primitives of the take by models after the photographs. Returns notes for the person.

    `ask(messages, schema)` returns the text of the language model, `show(meshes)` a PNG of meshes side by side as base64."""
    key = hashlib.sha256(json.dumps([VERSION, seed, images]).encode()).hexdigest()[:24]
    store = folder / f"{key}.json"
    try:
        kept = json.loads(store.read_text())
    except (OSError, ValueError):
        kept = {"models": {}, "missing": []}
    models, wanted, fresh = kept["models"], chosen(take["props"]), 0
    new = list({signature(prop): prop for prop in wanted if signature(prop) not in models}.values())
    for start in range(0, len(new), BATCH):
        batch = new[start:start + BATCH]
        order = "PLAN OF THE PLACE\n" + "\n".join(map(_line, wanted)) + "\n\nMODEL THESE NOW\n" + "\n".join(map(_line, batch))
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": [*_pictures(images), {"type": "text", "text": order}]}]
        found, missing, answer = _ask(ask, messages, batch, log)
        ready = [prop for prop in batch if found.get(prop["id"])]
        if ready:
            picture = show([build(found[prop["id"]]["parts"], _size(prop) if FRONTS[found[prop["id"]]["front"]] % 180 == 0 else _size(prop)[::-1]) for prop in ready])
            review = REVIEW.format(order=", ".join(prop["id"] for prop in ready))
            better, _, _ = _ask(ask, [*messages, {"role": "assistant", "content": answer},
                                      {"role": "user", "content": [*_pictures([["png", picture]]), {"type": "text", "text": review}]}], batch, log)
            found.update({name: model for name, model in better.items() if model})
        if answer:
            for prop in batch:
                models[signature(prop)] = found.get(prop["id"])
                fresh += bool(found.get(prop["id"]))
            kept["missing"] = list(dict.fromkeys([*kept["missing"], *missing]))[:8]
            folder.mkdir(parents=True, exist_ok=True)
            store.write_text(json.dumps(kept, ensure_ascii=False))
    done = 0
    for prop in wanted:
        model = models.get(signature(prop))
        if model:
            prop["mesh"], prop["sculpted"] = mesh_of(model, prop), True
            done += 1
    notes = [f"декорация по фото: вылеплено {done} из {len(wanted)} предметов" + ("" if fresh else ", взято из прошлого раза" if done else "")]
    if kept["missing"]:
        notes.append("на фото есть, а на карте нет: " + ", ".join(kept["missing"]))
    return notes
