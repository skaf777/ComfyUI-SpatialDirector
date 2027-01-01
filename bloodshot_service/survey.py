"""What the photographs show and the map does not have, and where it stands.

A language model that sees is good at pointing at things in a picture and poor at coordinates of a room. So it only draws
frames around things. From the frames of what the map already has this file finds where the photographer stood, and from
there every other frame becomes a place and a size in metres. Standard library only.
"""

import json
import math

MAX_EXTRAS, MAX_FAR, FAR_M = 16, 6, 140.0
FIT = 0.115         # mean error of the known frames, in picture heights, up to which a photo counts as understood
STANDS = ("floor", "ceiling", "far")
FACES = {"camera": 180.0, "away": 0.0, "left": 90.0, "right": -90.0}


def schema(known, people, fixed):
    number, text = {"type": "number"}, {"type": "string"}
    frame = {"type": "array", "items": number, "minItems": 4, "maxItems": 4}
    seen = {"type": "object", "properties": {"id": {"type": "string", "enum": known}, "frame": frame}, "required": ["id", "frame"], "additionalProperties": False}
    extra = {"type": "object", "properties": {
        "name": text, "look": text, "frame": frame, "stands": {"type": "string", "enum": list(STANDS)}, "base_visible": {"type": "boolean"},
        "width_m": number, "height_m": number, "depth_m": number, "faces": {"type": "string", "enum": list(FACES)},
        "seat_of": {"type": "string", "enum": ["", *people]}, "at": {"type": "string", "enum": ["", *fixed]}, "behind": {"type": "string", "enum": ["", *fixed]}},
        "required": ["name", "look", "frame", "stands", "base_visible", "width_m", "height_m", "depth_m", "faces", "seat_of", "at", "behind"], "additionalProperties": False}
    return {"type": "object", "properties": {"known": {"type": "array", "items": seen, "maxItems": 24}, "extra": {"type": "array", "items": extra, "maxItems": 14}},
            "required": ["known", "extra"], "additionalProperties": False}


SYSTEM = """You survey a film location from one photograph. You get the photograph and the list of what the plan of the place already has.
A frame is [left, top, right, bottom] in thousandths of the width and the height of the photograph, 0 to 1000, tight around the visible thing.

known: every listed thing and person you can clearly find in the photograph, with its frame. Skip what you are not sure of. When two listed
things look alike, use their places in the plan to tell them apart.

extra: what the photograph shows and the list does not have, the largest and most telling first, at most 14. This is what makes the place
recognisable: columns, arches, portals and door frames, canopies and overhanging roofs, stairs, galleries, sofas, tables, consoles, lamps, large plants
and palms, planters, curved walls and ribs, everything in the room behind a doorway, and on the horizon hills, islands, towers, large ships.
Not here: people, things on tables, reflections, shadows, carpets, patterns, clouds, sky, water.
- name: two or three words in Russian. look: its form in English in one sentence, as for a sculptor.
- stands: floor when it rests on the ground or floor; ceiling when it hangs or lies overhead, like a canopy or a beam; far when it belongs to the
  distant view.
- base_visible: true when the place where it touches the floor is visible and not cut off or hidden.
- width_m, height_m, depth_m: its true size in metres, judged against the people and the furniture. For far things 0.
- faces: where its front looks in the photograph: camera, away, left or right.
- at: the id of the listed wall, door or thing it is part of or stands directly at, like an arch around a doorway or plants in a planter. Otherwise "".
- behind: the id of the listed wall, door or window through which or behind which it is seen, like everything in a room behind a doorway.
  Otherwise "".
- seat_of: the id of the listed person who sits in it, when it is a chair, wheelchair or sofa missing from the list. Otherwise "".

Answer with JSON only."""


def question(take, known, people):
    lines = ["PLAN (x to the east, z to the south, y up, metres)"]
    for item in known:
        size = [2 * half for half in item["half"]]
        kind = {"wall": "wall", "opening": "door, window or passage"}.get(item["kind"], "thing")
        lines.append(f"- id {item['id']}: {item['name']}, {kind}, at x {item['center'][0]:.1f}, z {item['center'][2]:.1f}, {size[0]:.1f} wide, {size[1]:.1f} high, {size[2]:.1f} deep")
    lines += [f"- id {item['id']}: {item['name']}, person, at x {item['center'][0]:.1f}, z {item['center'][2]:.1f}" for item in people]
    return "\n".join(lines)


# --- the photographer -------------------------------------------------------------------------------------------------
def corners(item):
    c, s = math.cos(math.radians(item["yaw"])), math.sin(math.radians(item["yaw"]))
    (x, y, z), (hx, hy, hz) = item["center"], item["half"]
    return [[x + a * hx * c + d * hz * s, y + b * hy, z - a * hx * s + d * hz * c] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)]


def axes(view):
    """(right, up, forward) of a camera (x, y, z, yaw, pitch, log of the focal length in picture heights)."""
    yaw, pitch = view[3], view[4]
    forward = [math.sin(yaw) * math.cos(pitch), math.sin(pitch), math.cos(yaw) * math.cos(pitch)]
    right = [-math.cos(yaw), 0.0, math.sin(yaw)]
    up = [-math.sin(yaw) * math.sin(pitch), math.cos(pitch), -math.cos(yaw) * math.sin(pitch)]
    return right, up, forward


def seen_at(view, basis, point):
    """Place in the picture in picture heights from its middle, right and down, and the depth."""
    d = [a - b for a, b in zip(point, view)]
    right, up, forward = (sum(a * b for a, b in zip(d, axis)) for axis in basis)
    focal, depth = math.exp(view[5]), max(forward, 0.05)
    return right / depth * focal, -up / depth * focal, forward


def _errors(view, marks):
    """Differences between the frames that were drawn and those this camera would see."""
    basis, result = axes(view), []
    for frame, points, weight, used in marks:
        places = [seen_at(view, basis, p) for p in points]
        if max(p[2] for p in places) < 0.3:
            result += [3.0 * weight] * 4
            continue
        front = [p for p in places if p[2] >= 0.05] or places
        guess = (min(p[0] for p in front), min(p[1] for p in front), max(p[0] for p in front), max(p[1] for p in front))
        for g, f, use in zip(guess, frame, used):
            e = max(-3.0, min(3.0, g - f)) * weight * use
            result.append(math.copysign(math.sqrt(0.24 * abs(e) - 0.0144), e) if abs(e) > 0.12 else e)   # a wrong frame does not pull everything along
    result += [0.03 * (view[4] + 0.1), 0.03 * view[5]]   # photographs are rarely steep or very long
    return result


def _solve(rows, right):
    n = len(right)
    m = [list(row) + [value] for row, value in zip(rows, right)]
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(m[i][k]))
        if abs(m[p][k]) < 1e-12:
            return None
        m[k], m[p] = m[p], m[k]
        for i in range(n):
            if i != k:
                f = m[i][k] / m[k][k]
                m[i] = [a - f * b for a, b in zip(m[i], m[k])]
    return [m[k][n] / m[k][k] for k in range(n)]


def _refine(view, marks, floor):
    def legal(v):
        return [v[0], min(floor + 14, max(floor + 0.3, v[1])), v[2], v[3], min(0.6, max(-1.2, v[4])), min(1.6, max(-0.5, v[5]))]

    errors, damp = _errors(view, marks), 1e-2
    cost = sum(e * e for e in errors)
    for _ in range(40):
        slopes = []
        for k, step in enumerate((0.02, 0.02, 0.02, 0.002, 0.002, 0.004)):
            moved = list(view)
            moved[k] += step
            slopes.append([(a - b) / step for a, b in zip(_errors(moved, marks), errors)])
        normal = [[sum(a * b for a, b in zip(p, q)) for q in slopes] for p in slopes]
        pull = [-sum(a * b for a, b in zip(p, errors)) for p in slopes]
        better = False
        for _ in range(6):
            step = _solve([[v * (1 + damp) + 1e-9 if i == k else v for k, v in enumerate(row)] for i, row in enumerate(normal)], pull)
            if step is not None:
                trial = legal([a + b for a, b in zip(view, step)])
                found = _errors(trial, marks)
                total = sum(e * e for e in found)
                if total < cost:
                    better, gain = True, cost - total
                    view, errors, cost, damp = trial, found, total, max(damp / 5, 1e-7)
                    break
            damp *= 6
        if not better or gain < 1e-8:
            break
    return cost, view


def photographer(frames, things, aspect, floor=0.0):
    """Where the photo was taken from: (camera, mean error in picture heights) or None.
    `frames` are {id: frame in picture heights from the middle}, `things` the map things and people of these ids."""
    marks = []
    for key, frame in frames.items():
        item = things[key]
        edge = aspect / 2 - 0.012
        used = [float(frame[0] > -edge), float(frame[1] > -0.488), float(frame[2] < edge), float(frame[3] < 0.488)]
        # People sit and stand in the photographs where the map has them; walls are mostly cut off or hidden.
        weight = 0.5 if item["kind"] == "wall" else 1.0
        marks.append((frame, corners(item), weight, used))
    if sum(1 for mark in marks if sum(mark[3]) >= 2) < 3:
        return None
    middle = [sum(things[key]["center"][k] for key in frames) / len(frames) for k in range(3)]
    size = max(math.dist(things[key]["center"], middle) for key in frames)
    starts = []
    for turn in range(24):
        a = 2 * math.pi * turn / 24
        for near in (0.9, 1.6, 2.6):
            far = near * max(size, 1.5) + 1.0
            for rise in (1.4, 3.5):
                for focal in (0.25, 0.75):
                    eye = [middle[0] - math.sin(a) * far, floor + rise, middle[2] - math.cos(a) * far]
                    view = [*eye, a, math.atan2(middle[1] - eye[1], far), focal]
                    starts.append((sum(e * e for e in _errors(view, marks)), view))
    starts.sort(key=lambda item: item[0])
    cost, view = min((_refine(view, marks, floor) for _, view in starts[:14]), key=lambda item: item[0])
    basis, total, count = axes(view), 0.0, 0
    for frame, points, weight, used in marks:
        if weight < 1:
            continue
        places = [seen_at(view, basis, p) for p in points]
        guess = (min(p[0] for p in places), min(p[1] for p in places), max(p[0] for p in places), max(p[1] for p in places))
        miss = [min(0.5, abs(g - f)) for g, f, use in zip(guess, frame, used) if use]
        total, count = total + sum(miss), count + len(miss)
    return view, (total / count if count else 1.0)


# --- from a frame to a place ------------------------------------------------------------------------------------------
def _ray(view, basis, x, y):
    focal = math.exp(view[5])
    ray = [f + r * x / focal - u * y / focal for r, u, f in zip(*basis)]
    return ray   # one metre of depth along the view


def _snap(degrees, grid):
    return grid + 90 * round((degrees - grid) / 90)


def _reach(item, view, way):
    """Distance along a level direction at which it passes the middle plane of something flat or the centre of something round."""
    c, s = math.cos(math.radians(item["yaw"])), math.sin(math.radians(item["yaw"]))
    d = item["center"][0] - view[0], item["center"][2] - view[2]
    across = (s, c) if item["half"][0] >= item["half"][2] else (c, -s)
    speed = way[0] * across[0] + way[1] * across[1]
    if min(item["half"][0], item["half"][2]) < 0.35 * max(item["half"][0], item["half"][2]) and abs(speed) > 0.2:
        return (d[0] * across[0] + d[1] * across[1]) / speed
    return d[0] * way[0] + d[1] * way[1]


def locate(item, view, aspect, floor, people, grid, number, fixed=None, top=3.2):
    """One extra thing as a prop of the scene, or None when its place cannot be told."""
    left, top, right, bottom = item["frame"]
    basis = axes(view)
    width, height = right - left, bottom - top
    if width < 0.015 or height < 0.01:
        return None
    sizes = [min(60.0, max(0.05, float(item[name]))) if item[name] > 0 else 0.0 for name in ("width_m", "height_m", "depth_m")]
    focal, yaw = math.exp(view[5]), math.degrees(view[3])
    prop = {"id": f"photo_{number}", "name": str(item["name"])[:60] or "предмет", "about": str(item["look"])[:200], "kind": "prop", "photo": True,
            "far": item["stands"] == "far", "clear": False, "yaw": round(_snap(yaw + FACES[item["faces"]], grid) % 360, 2)}
    if prop["far"]:
        a, b = _ray(view, basis, (left + right) / 2, bottom), _ray(view, basis, (left + right) / 2, top)
        low, high = (view[1] + ray[1] * FAR_M for ray in (a, b))
        half = [width / focal * FAR_M / 2, max(1.0, (high - low) / 2), min(20.0, width / focal * FAR_M / 4)]
        prop.update(center=[view[0] + a[0] * FAR_M, (low + high) / 2, view[2] + a[2] * FAR_M], half=half, yaw=round((yaw + 180) % 360, 2))
        return prop
    seat = people.get(item["seat_of"])
    cut = left < -aspect / 2 + 0.012 or right > aspect / 2 - 0.012, top < -0.488, bottom > 0.488
    ray = _ray(view, basis, (left + right) / 2, bottom)
    guesses = []
    if sizes[1] and not (cut[1] or cut[2]):
        guesses.append(focal * sizes[1] / height)
    if sizes[0] and not cut[0]:
        guesses.append(focal * sizes[0] / width)
    guess = sum(guesses) / len(guesses) if guesses else None
    fixed, level = fixed or {}, math.hypot(ray[0], ray[2]) or 1.0
    way = ray[0] / level, ray[2] / level
    host, screen, depth = fixed.get(item["at"]), fixed.get(item["behind"]), None
    if seat is not None:
        depth = sum((a - b) * c for a, b, c in zip(seat["center"], view, basis[2]))
    elif item["stands"] == "floor" and item["base_visible"] and not cut[2] and ray[1] < -0.03:
        depth = (floor - view[1]) / ray[1]
        if guess and not 0.4 < depth / guess < 2.5:
            depth = guess if depth > guess else depth   # a hidden foot looks farther away than it is
    elif item["stands"] == "ceiling":
        up = _ray(view, basis, 0.0, bottom)[1]
        if not cut[2] and up > 0.03:
            depth = (floor + top - view[1]) / up
        if guess and (depth is None or not 0.4 < depth / guess < 2.5):
            depth = guess
    if host is not None and seat is None and item["stands"] != "ceiling":
        depth = _reach(host, view, way) / level
    depth = depth or guess
    if depth is None and (item["stands"] == "ceiling" or host is not None or screen is not None):
        depth = _reach(screen or host, view, way) / level if screen or host else 6.0
    if depth and screen is not None:
        depth = max(depth, _reach(screen, view, way) / level + 0.4)
    if not depth or not 0.6 < depth < 90:
        return None
    wide = sizes[0] if cut[0] and sizes[0] else width / focal * depth
    tall = sizes[1] if (cut[1] or cut[2] or not item["base_visible"] and item["stands"] == "floor") and sizes[1] else height / focal * depth
    # The frame of something seen at an angle holds its depth too.
    deep = sizes[2] or min(wide, 1.0)
    if item["faces"] in ("left", "right") and sizes[0]:
        wide, deep = max(0.1, sizes[0]), max(0.1, wide if not sizes[2] else sizes[2])
    wide, tall, deep = (min(40.0, max(0.05, v)) for v in (wide, tall, deep))
    back = 0.0 if seat is not None else deep / 2 if item["faces"] in ("camera", "away") else wide / 2
    if host is not None:
        back = 0.0
    far = depth * level + back
    center = [view[0] + way[0] * far, 0.0, view[2] + way[1] * far]
    if item["stands"] == "ceiling":
        center[1] = max(floor + 2.2, view[1] + _ray(view, basis, 0.0, bottom)[1] * depth) + tall / 2
    else:
        center[1] = floor + tall / 2
    if host is not None and item["stands"] != "ceiling":
        prop["at"] = item["at"]
        flat = min(host["half"][0], host["half"][2]) < 0.35 * max(host["half"][0], host["half"][2])
        if flat:   # around a door, along a wall
            turn = host["yaw"] + (0 if host["half"][0] >= host["half"][2] else 90)
            away = (turn - (yaw + 180) + 180) % 360 - 180
            prop["yaw"] = round((turn if abs(away) <= 90 else turn + 180) % 360, 2)
            length = 2 * max(host["half"][0], host["half"][2])
            if host["kind"] == "opening" and wide > 0.6 * length:
                center[0], center[2], wide = host["center"][0], host["center"][2], max(wide, length * 1.06) if wide < 1.5 * length else length * 1.1
                tall = max(tall, (host["center"][1] + host["half"][1] - floor) * 1.05) if tall < 8 else 2 * host["half"][1] * 1.1
        else:
            center[0], center[2] = host["center"][0], host["center"][2]
            wide, deep = max(wide, 1.6 * host["half"][0]), max(deep, 1.6 * host["half"][2])
    if seat is not None:
        center[0], center[2], prop["yaw"], prop["clear"] = seat["center"][0], seat["center"][2], seat["yaw"], True
    prop.update(center=center, half=[wide / 2, tall / 2, deep / 2], overhead=item["stands"] == "ceiling", seat=item["seat_of"] if seat else "")
    return prop


def _crossing(solid, a, b, height):
    """Share of the way from a to b (x, z) at which it meets an upright box that stands at this height, or None."""
    if not solid["center"][1] - solid["half"][1] < height < solid["center"][1] + solid["half"][1]:
        return None
    c, s, low, high = math.cos(math.radians(solid["yaw"])), math.sin(math.radians(solid["yaw"])), 0.0, 1.0
    into = lambda p: ((p[0] - solid["center"][0]) * c - (p[1] - solid["center"][2]) * s, (p[0] - solid["center"][0]) * s + (p[1] - solid["center"][2]) * c)
    for p, q, half in zip(into(a), into(b), (solid["half"][0], solid["half"][2])):
        d = q - p
        if abs(d) < 1e-9:
            if abs(p) > half:
                return None
            continue
        first, second = sorted(((-half - p) / d, (half - p) / d))
        low, high = max(low, first), min(high, second)
    return low if low < high else None


def _plan(item):
    points = corners(item)
    return [min(p[k] for p in points) for k in range(3)], [max(p[k] for p in points) for k in range(3)]


def overlap(a, b):
    """Share of the smaller thing's floor area under the other, when they share some height."""
    (al, ah), (bl, bh) = _plan(a), _plan(b)
    if min(ah[1], bh[1]) - max(al[1], bl[1]) < 0.1 * min(ah[1] - al[1], bh[1] - bl[1]):
        return 0.0
    x, z = (max(0.0, min(ah[k], bh[k]) - max(al[k], bl[k])) for k in (0, 2))
    return x * z / max(1e-6, min((ah[0] - al[0]) * (ah[2] - al[2]), (bh[0] - bl[0]) * (bh[2] - bl[2])))


def behind(prop, item, frames, places, view):
    """How far a thing must at least be because something in front of it hides its foot; 0 when nothing does."""
    need, (left, _, right, bottom) = 0.0, item["frame"]
    for key, (a, top, b, low) in frames.items():
        if key in places and top - 0.03 < bottom < low and min(right, b) - max(left, a) > 0.5 * (right - left):
            other = places[key]
            way = [prop["center"][0] - view[0], prop["center"][2] - view[2]]
            length = math.hypot(*way) or 1.0
            need = max(need, _reach(other, view, (way[0] / length, way[1] / length)) + min(other["half"][0], other["half"][2]) + 0.2)
    return need


def push(prop, view, least, walls, floor):
    """Move a thing along the line of sight: behind what hides it, and never through the wall of a room. Its size follows."""
    way = [prop["center"][0] - view[0], prop["center"][2] - view[2]]
    old = math.hypot(*way) or 1.0
    deep = min(prop["half"][0], prop["half"][2])
    far = max(old, least + deep if least else 0.0)
    for solid in walls:
        hit = _crossing(solid, (view[0], view[2]), (view[0] + way[0] / old * far, view[2] + way[1] / old * far), floor + 1.2)
        if hit is not None:
            far = max(1.0, hit * far - max(deep, 0.3) - 0.1)
    if abs(far - old) > 0.01:
        k, low = far / old, prop["center"][1] - prop["half"][1]
        prop["half"] = [half * min(k, 4.0) for half in prop["half"]]
        prop["center"] = [view[0] + way[0] * k, low + prop["half"][1], view[2] + way[1] * k]


def settle(found, take, view):
    """Keep what does not repeat the map; move what would stand in a person a little away from the camera."""
    furniture = [p for p in take["props"] if p["kind"] != "wall" and p["half"][1] > 0.12 and not p.get("photo")]
    people = [dict(a, half=[a["half"][0] + 0.15, a["half"][1], a["half"][2] + 0.15]) for a in take["actors"]]
    kept = []
    for prop in found:
        if prop["far"]:
            if sum(p["far"] for p in kept) < MAX_FAR:
                kept.append(prop)
            continue
        # A thing of the map seen once more is not new; palms that rise from its low planter are.
        if not prop["overhead"] and any(overlap(prop, other) > 0.35 and prop["half"][1] < 2 * other["half"][1] for other in furniture):
            continue
        if not prop["seat"] and not prop.get("at") and not prop["overhead"]:
            way = [prop["center"][0] - view[0], prop["center"][2] - view[2]]
            length = math.hypot(*way) or 1.0
            for _ in range(13):
                if not any(overlap(prop, other) > 0 for other in people):
                    break
                prop["center"] = [prop["center"][0] + way[0] / length * 0.25, prop["center"][1], prop["center"][2] + way[1] / length * 0.25]
            else:
                continue
        kept.append(prop)
    return kept


def merge(groups):
    """One list out of what several photographs showed; the same thing seen twice stays once."""
    result = []
    for group in groups:
        before = list(result)   # two things of one photograph are two things
        for prop in group:
            twin = any(other["far"] == prop["far"] and (math.dist(other["center"], prop["center"]) < 12 if prop["far"] else overlap(other, prop) > 0.3
                                                              and 0.5 < other["half"][1] / prop["half"][1] < 2) for other in before)
            if not twin and len(result) < MAX_EXTRAS:
                result.append(prop)
    return result


def read_frames(answer, width, height):
    """(known, extra) of a model's answer, frames in picture heights from the middle of the picture."""
    data = json.loads(answer[answer.index("{"):answer.rindex("}") + 1])

    def frame(values):
        a, b, c, d = (min(1000.0, max(0.0, float(v))) / 1000 for v in values)
        if c - a < 0.004 or d - b < 0.004:
            raise ValueError("empty frame")
        return [(a - 0.5) * width / height, b - 0.5, (c - 0.5) * width / height, d - 0.5]

    known, extra = {}, []
    for item in data.get("known") or []:
        try:
            known.setdefault(str(item["id"]), frame(item["frame"]))
        except (KeyError, TypeError, ValueError):
            continue
    for item in data.get("extra") or []:
        try:
            row = {"name": str(item["name"]), "look": str(item.get("look") or ""), "frame": frame(item["frame"]), "seat_of": str(item.get("seat_of") or ""),
                   "stands": item["stands"] if item.get("stands") in STANDS else "floor", "base_visible": item.get("base_visible") is not False,
                   "faces": item["faces"] if item.get("faces") in FACES else "camera",
                   "at": str(item.get("at") or ""), "behind": str(item.get("behind") or ""),
                   **{name: max(0.0, float(item.get(name) or 0)) for name in ("width_m", "height_m", "depth_m")}}
        except (KeyError, TypeError, ValueError):
            continue
        extra.append(row)
    return known, extra


def grown(frames, things, view):
    """{id: height} of furniture that is clearly taller in the photograph than its box on the map."""
    basis, result = axes(view), {}
    for key, frame in frames.items():
        item = things[key]
        if item["kind"] != "prop" or frame[1] < -0.488 or frame[3] > 0.488:
            continue
        low, whole = item["center"][1] - item["half"][1], 2 * item["half"][1]

        def top(height):
            box = dict(item, center=[item["center"][0], low + height / 2, item["center"][2]], half=[item["half"][0], height / 2, item["half"][2]])
            places = [seen_at(view, basis, p) for p in corners(box)]
            return min(p[1] for p in places), sum(p[0] for p in places) / 8

        if abs(top(whole)[1] - (frame[0] + frame[2]) / 2) > 0.12 or top(whole * 1.5)[0] < frame[1]:
            continue
        height = whole * 1.5
        while height < 3.0 and top(height)[0] > frame[1]:
            height += 0.05
        result[key] = round(height, 2)
    return result


def survey(take, photo, size, ask, log):
    """(extras of one photograph, heights of map things that are taller in it); None when it could not be matched with the map."""
    people = [a for a in take["actors"] if a["human"]]
    known = [p for p in take["props"] + take["openings"] if not p.get("photo") and (max(p["half"]) * 2 > 0.4)][:60]
    things = {item["id"]: item for item in known + people}
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/{photo[0]};base64,{photo[1]}"}},
                                             {"type": "text", "text": question(take, known, people)}]}]
    answer = ask(messages, schema([p["id"] for p in known + people], [p["id"] for p in people], [p["id"] for p in known]))
    log(f"survey: {answer}")
    try:
        frames, extra = read_frames(answer, *size)
    except ValueError:
        return None
    frames = {key: frame for key, frame in frames.items() if key in things}
    floor = min([a["ground"] for a in people if isinstance(a.get("ground"), (int, float))] or [0.0])
    camera = photographer(frames, things, size[0] / size[1], floor)
    if camera is None or camera[1] > FIT:
        log(f"survey: the photograph does not fit the map, error {camera[1] if camera else 1:.3f}")
        return None
    view, error = camera
    log("survey: camera " + ", ".join(f"{v:.2f}" for v in view) + f", error {error:.3f}")
    grid = next((p["yaw"] for p in take["props"] if p["kind"] == "wall"), 0.0) % 90
    walls = [dict(solid, owner=p) for p in take["props"] if p["kind"] == "wall" for solid in p["solids"]]
    top = max([p["high"][1] for p in take["props"] if p["kind"] == "wall" and p["high"][1] - floor < 8] or [floor + 3.2]) - floor
    found, places = [], dict(things)
    for number, item in enumerate(extra):
        prop = locate(item, view, size[0] / size[1], floor, {p["id"]: p for p in people}, grid, 0, things, top)
        found.append(prop)
        if prop and not prop["far"]:
            places[number] = prop
    shown = {**frames, **{number: item["frame"] for number, item in enumerate(extra)}}
    for number, (prop, item) in enumerate(zip(found, extra)):
        if prop and not (prop["far"] or prop["overhead"] or prop["seat"] or prop.get("at")):
            hidden = {} if item["base_visible"] else {key: frame for key, frame in shown.items() if key != number}
            push(prop, view, behind(prop, item, hidden, places, view), walls, floor)
    return settle([prop for prop in found if prop], take, view), grown(frames, things, view)
