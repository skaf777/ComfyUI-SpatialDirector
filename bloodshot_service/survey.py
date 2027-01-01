"""What the photographs show and the map does not have, and where it stands.

A language model that sees is good at pointing at things in a picture and poor at coordinates of a room. So it only draws
frames around things. From the frames of what the map already has this file finds where the photographer stood, and from
there every other frame becomes a place and a size in metres. Standard library only.
"""

import itertools
import json
import math

import scenery

MAX_EXTRAS, MAX_FAR = 16, 8
FIT = 0.14          # mean error of people and of the better half of the other frames, in picture heights, up to which a photo counts as understood
STANDS = ("floor", "ceiling")
FACES = {"camera": 180.0, "away": 0.0, "left": 90.0, "right": -90.0}


def schema(known, people, fixed):
    number, text = {"type": "number"}, {"type": "string"}
    frame = {"type": "array", "items": number, "minItems": 4, "maxItems": 4}
    seen = {"type": "object", "properties": {"id": {"type": "string", "enum": known}, "frame": frame, "faces": {"type": "string", "enum": ["", *FACES]}},
            "required": ["id", "frame", "faces"], "additionalProperties": False}
    extra = {"type": "object", "properties": {
        "name": text, "look": text, "frame": frame, "stands": {"type": "string", "enum": list(STANDS)}, "base_visible": {"type": "boolean"},
        "width_m": number, "height_m": number, "depth_m": number, "faces": {"type": "string", "enum": list(FACES)},
        "seat_of": {"type": "string", "enum": ["", *people]}, "at": {"type": "string", "enum": ["", *fixed]}, "behind": {"type": "string", "enum": ["", *fixed]}},
        "required": ["name", "look", "frame", "stands", "base_visible", "width_m", "height_m", "depth_m", "faces", "seat_of", "at", "behind"], "additionalProperties": False}
    point = {"type": "array", "items": number, "minItems": 2, "maxItems": 2}
    far = {"type": "object", "properties": {"name": text, "outline": {"type": "array", "items": point, "minItems": 2, "maxItems": 24}}, "required": ["name", "outline"], "additionalProperties": False}
    return {"type": "object", "properties": {"known": {"type": "array", "items": seen, "maxItems": 24}, "extra": {"type": "array", "items": extra, "maxItems": 12}, "far": {"type": "array", "items": far, "maxItems": MAX_FAR}},
            "required": ["known", "extra", "far"], "additionalProperties": False}


SYSTEM = """You survey a film location from one photograph. You get the photograph, the description of the scene and the list of what the plan of the
place already has. A frame is [left, top, right, bottom] in thousandths of the width and the height of the photograph, 0 to 1000, tight around the
visible thing.

known: every listed thing and person you can clearly find in the photograph, with its frame. Skip what you are not sure of.
- People first. Tell them apart by hair, clothes and seat as the description says, never by their order in the list. The photograph may be taken from any
  side: what is west on the plan can be on the right.
- faces: for a person where the face looks: camera when one sees the face from the front, away when one sees the back of the head, left or right for a
  profile towards that side of the picture. For things "".

extra: what the photograph shows and the list does not have, the largest and most telling first, at most 12. This is what makes the place
recognisable: columns, arches, portals and door frames, canopies and overhanging roofs, stairs, galleries, sofas, tables, consoles, lamps, large plants
and trees, curved walls and ribs, everything in the room behind a doorway.
Not here: people, things on tables, reflections, shadows, carpets, patterns, clouds, sky, water.
- name: two or three words in Russian. look: its form in English in one sentence, as for a sculptor.
- stands: floor when it rests on the ground or floor; ceiling when it hangs or lies overhead, like a canopy or a beam.
- base_visible: true when the place where it touches the floor is visible and not cut off or hidden.
- width_m, height_m, depth_m: its true size in metres, judged against the people and the furniture.
- faces: where its front looks in the photograph: camera, away, left or right.
- at: the id of the listed wall, door or thing it is part of or stands directly at, like an arch around a doorway or plants in a planter. Otherwise "".
- behind: the id of the listed wall, door or window through which or behind which it is seen, like everything in a room behind a doorway.
  Otherwise "".
- seat_of: the id of the listed person who sits in it, when it is a chair, wheelchair or sofa missing from the list. Otherwise "".

far: the distant view outside, each large form for itself: towers, every group of buildings on a shore or a slope, a skyline, bridges, hills, mountains,
islands, a distant wood, large ships. Small ones count too: a city on the horizon is the strongest landmark. Not the horizon line, water, sky, clouds.
[] when no distance is seen.
- name: two or three words in Russian.
- outline: points [x, y] in thousandths along the upper edge of its silhouette, from its lower left corner over the top to its lower right corner, 4 for
  a plain tower, up to 24 for a skyline or a ridge. Follow every step of the roofs.

Answer with JSON only."""


def _seen_by(item):
    about = " ".join(str(item.get("about") or "").split())
    return f"; {about[:220]}" if about else ""


def _story(take):
    return "DESCRIPTION OF THE SCENE\n" + take.get("storyboard", "")[:5000].strip()


def question(take, known, people):
    lines = [_story(take), "", "PLAN (x to the east, z to the south, y up, metres)"]
    for item in known:
        size = [2 * half for half in item["half"]]
        kind = {"wall": "wall", "opening": "door, window or passage"}.get(item["kind"], "thing")
        lines.append(f"- id {item['id']}: {item['name']}, {kind}, at x {item['center'][0]:.1f}, z {item['center'][2]:.1f}, {size[0]:.1f} wide, {size[1]:.1f} high, {size[2]:.1f} deep")
    lines += [f"- id {item['id']}: {item['name']}, person, at x {item['center'][0]:.1f}, z {item['center'][2]:.1f}{_seen_by(item)}" for item in people]
    return "\n".join(lines)


# --- along the edges --------------------------------------------------------------------------------------------------
MAX_EDGES = 12

EDGES = """You dress the edges of a film location after photographs. You get the photographs, the description of the scene and the long edges of its plan:
walls, railings, fences. The plan is poor: where a photograph shows a long planter full of plants it often has one small box. The photographs are right.

Go through the edges one by one. Look in every photograph along the whole edge, also behind the people, and say what runs or stands along it.
- seen: true when a photograph shows this edge or what stands along it.
- height_m: the true height of the edge itself in metres, a glass railing is about 1.1. 0 when you cannot tell.
- rows: what stretches along it, as one long thing or as many like things side by side: a long planter or bed full of plants, a hedge, a line of trees,
  columns, shelves, a counter, a bench, seats, lamps, parked cars. [] when nothing does. Never the edge itself, never people or a single thing.
  - name: two or three words in Russian. look: the whole stretch in English in one sentence.
  - beyond: true when it stands on the far side of the edge, outside the place.
  - whole: true when it takes most of the edge, false when it takes only a part; then middle_x, middle_z are its middle on the plan and length_m its length.
  - base_m: height in metres of the continuous part below: the trough, the kerb, the counter; 0 when the pieces stand on the floor. depth_m: how deep it is.
  - kinds: one to three kinds of pieces that stand side by side in it, the tallest first, each with its look in English as for a sculptor, and the size of
    one piece in metres, without the base. Plants differ: tall palms, broad leaves, low bushes. [] for a plain counter or kerb.
  - regular: true for built things in even steps, false for what grows.
  - replaces: the ids of things listed at this edge that are only a small piece of this stretch. Otherwise [].

Answer with JSON only, with every listed edge once."""


def edges_schema(ids, things):
    number, text, flag = {"type": "number"}, {"type": "string"}, {"type": "boolean"}
    made = lambda fields: {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
    kind = made({"look": text, "width_m": number, "height_m": number})
    row = made({"name": text, "look": text, "beyond": flag, "whole": flag, "middle_x": number, "middle_z": number, "length_m": number, "base_m": number, "depth_m": number,
                "regular": flag, "kinds": {"type": "array", "items": kind, "maxItems": 3},
                "replaces": {"type": "array", "items": {"type": "string", "enum": things} if things else text, "maxItems": 4}})
    edge = made({"id": {"type": "string", "enum": ids}, "seen": flag, "height_m": number, "rows": {"type": "array", "items": row, "maxItems": 2}})
    return made({"edges": {"type": "array", "items": edge, "maxItems": len(ids)}})


def _side(x, z):
    """Compass word of a level direction; z runs to the south."""
    names = ("south", "south-east", "east", "north-east", "north", "north-west", "west", "south-west")
    return names[round(math.degrees(math.atan2(x, z)) / 45) % 8]


def long_edges(take, known, inner):
    """What closes the place on a side: long and narrow things that stand on the ground, the nearest to the people first."""
    result = []
    for item in known:
        low, high = sorted((item["half"][0], item["half"][2]))
        if item["kind"] != "opening" and high >= 1.0 and low < 0.3 * high and (item["kind"] == "wall" or item["half"][1] < high):
            way, across = scenery.nearest(item, inner)
            result.append((way, item, across))
    return [(item, across) for _, item, across in sorted(result, key=lambda entry: entry[0])[:MAX_EDGES]]


def ask_edges(take, photos, known, people, views, inner, aspects, ask, log):
    """{edge id: answer}: what stands along every edge of the place, asked edge by edge with all photographs at once."""
    edges = long_edges(take, known, inner)
    if not edges:
        return {}
    lines = [_story(take), "", "PLAN (x to the east, z to the south, metres)"]
    lines += [f"- {p['name']} is at x {p['center'][0]:.1f}, z {p['center'][2]:.1f}{_seen_by(p)}" for p in people]
    for number, view in enumerate(views):
        if view:
            forward = axes(view)[2]
            lines.append(f"Photograph {number + 1} was taken at x {view[0]:.1f}, z {view[2]:.1f} and looks to the {_side(forward[0], forward[2])}; "
                         f"its right side is {_side(-math.cos(view[3]), math.sin(view[3]))}.")
    lines += ["", "EDGES"]
    nearby = {}
    for item, across in edges:
        near = [p for p in known if p["kind"] not in ("wall", "opening") and p is not item and max(p["half"][0], p["half"][2]) < 0.6 * max(item["half"][0], item["half"][2])
                and scenery.nearest(item, (p["center"][0], p["center"][2]))[0] < 1.2 + min(p["half"][0], p["half"][2])]
        nearby[item["id"]] = [p["id"] for p in near]
        lines.append(f"- id {item['id']}: {item['name']}, {'wall' if item['kind'] == 'wall' else 'railing, fence or barrier'} on the {_side(-across[0], -across[1])} side, "
                     f"{2 * max(item['half'][0], item['half'][2]):.1f} long, middle at x {item['center'][0]:.1f}, z {item['center'][2]:.1f}"
                     + ("; listed at it: " + ", ".join(f"{p['name']} (id {p['id']}, {2 * max(p['half'][0], p['half'][2]):.1f} m)" for p in near) if near else ""))
        for number, view in enumerate(views):
            place = framed(item, view, aspects[number]) if view else None
            if place:
                lines.append(f"  photograph {number + 1} has it about at {place}")
    messages = [{"role": "system", "content": EDGES},
                {"role": "user", "content": [*({"type": "image_url", "image_url": {"url": f"data:image/{kind};base64,{data}"}} for kind, data in photos),
                                             {"type": "text", "text": "\n".join(lines)}]}]
    answer = ask(messages, edges_schema([item["id"] for item, _ in edges], sorted({key for keys in nearby.values() for key in keys})))
    log(f"edges: {answer}")
    try:
        data = json.loads(answer[answer.index("{"):answer.rindex("}") + 1])
        return {str(entry["id"]): entry for entry in reversed(data["edges"]) if isinstance(entry, dict) and str(entry.get("id")) in nearby}
    except (ValueError, KeyError, TypeError):
        return {}


def framed(item, view, aspect):
    """Frame in thousandths in which a camera sees a thing of the plan, as text; None when it does not."""
    basis, c, s = axes(view), math.cos(math.radians(item["yaw"])), math.sin(math.radians(item["yaw"]))
    places = []
    for k in range(21):
        for h in (-1, 1):
            a = (k - 10) / 10 * max(item["half"][0], item["half"][2])
            x, z = (a * c, -a * s) if item["half"][0] >= item["half"][2] else (a * s, a * c)
            x, y, depth = seen_at(view, basis, [item["center"][0] + x, item["center"][1] + h * item["half"][1], item["center"][2] + z])
            if depth > 0.3 and abs(x) < aspect / 2 and abs(y) < 0.5:
                places.append((round((x / aspect + 0.5) * 1000), round((y + 0.5) * 1000)))
    if len(places) < 3:
        return None
    return [min(p[0] for p in places), min(p[1] for p in places), max(p[0] for p in places), max(p[1] for p in places)]


def edge_rows(answers, take, known, people, inner, floor, walls_grid):
    """(stretches, heights of edges, replaced things) of the answers about the edges."""
    things, rows, tall, gone = {p["id"]: p for p in known}, [], {}, []
    bodies = [dict(a, half=[a["half"][0] + 0.15, a["half"][1], a["half"][2] + 0.15]) for a in people]
    for key, answer in answers.items():
        host = things[key]
        try:
            height = float(answer.get("height_m") or 0)
            low, high = (host["center"][1] + side * host["half"][1] - floor for side in (-1, 1))
            if host["kind"] != "wall" and answer.get("seen") is not False and 0.3 < height < 4 and (low > 0.3 or not 0.75 < high / height < 1.3):
                tall[key] = [round(floor, 2), round(floor + height, 2)]   # the map often has only the handrail
        except (TypeError, ValueError):
            pass
        for item in answer.get("rows") or []:
            try:
                row = {"name": str(item["name"]), "look": str(item.get("look") or ""), "along": key, "beyond": item.get("beyond") is True, "regular": item.get("regular") is True,
                       "foot": None, "part": None if item.get("whole") is not False else [float(item[name]) for name in ("middle_x", "middle_z", "length_m")],
                       "base_m": float(item.get("base_m") or 0), "depth_m": float(item.get("depth_m") or 0), "kinds": _kinds(item)}
                named = [str(v) for v in item.get("replaces") or []]
            except (AttributeError, KeyError, TypeError, ValueError):
                continue
            taken = [p["id"] for p in take["props"] if p["id"] in named and p["kind"] != "wall" and p["id"] != key and not any(overlap(p, person) > 0 for person in people)]
            others = [p for p in known if p["kind"] not in ("wall", "opening") and p["id"] not in taken and p["id"] != key]
            prop = scenery.stretch(row, None, None, 1, floor, things, inner, walls_grid, bodies + others, take["openings"])
            if prop:
                rows.append(prop)
                gone += taken
    return rows, tall, gone


def _kinds(item):
    result = []
    for kind in (item.get("kinds") or [])[:3]:
        if float(kind.get("height_m") or 0) > 0:
            result.append({"look": str(kind.get("look") or ""), "width_m": max(0.0, float(kind.get("width_m") or 0)), "height_m": float(kind["height_m"])})
    return result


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


def _errors(view, marks, floor=0.0, loose=0.03):
    """Differences between the frames that were drawn and those this camera would see. `loose` is how wrong the frames are on the whole:
    the less they can be trusted, the more counts how photographs usually are taken."""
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
    result += [loose * (view[4] + 0.12) / 0.3, loose * (view[5] - 0.15) / 0.4, loose * (view[1] - floor - 1.9) / 1.3]   # level, no long lens, from the height of a person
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


def _refine(view, marks, floor, loose=0.03):
    def legal(v):
        return [v[0], min(floor + 14, max(floor + 0.3, v[1])), v[2], v[3], min(0.6, max(-1.2, v[4])), min(1.6, max(-0.5, v[5]))]

    errors, damp = _errors(view, marks, floor, loose), 1e-2
    cost = sum(e * e for e in errors)
    for _ in range(40):
        slopes = []
        for k, step in enumerate((0.02, 0.02, 0.02, 0.002, 0.002, 0.004)):
            moved = list(view)
            moved[k] += step
            slopes.append([(a - b) / step for a, b in zip(_errors(moved, marks, floor, loose), errors)])
        normal = [[sum(a * b for a, b in zip(p, q)) for q in slopes] for p in slopes]
        pull = [-sum(a * b for a, b in zip(p, errors)) for p in slopes]
        better = False
        for _ in range(6):
            step = _solve([[v * (1 + damp) + 1e-9 if i == k else v for k, v in enumerate(row)] for i, row in enumerate(normal)], pull)
            if step is not None:
                trial = legal([a + b for a, b in zip(view, step)])
                found = _errors(trial, marks, floor, loose)
                total = sum(e * e for e in found)
                if total < cost:
                    better, gain = True, cost - total
                    view, errors, cost, damp = trial, found, total, max(damp / 5, 1e-7)
                    break
            damp *= 6
        if not better or gain < 1e-8:
            break
    return cost, view


def _whole(person):
    """The box of a person with the legs: the map keeps somebody who sits as a trunk at the height of the seat."""
    low, ground = person["center"][1] - person["half"][1], person.get("ground")
    if not isinstance(ground, (int, float)) or not 0.15 < low - ground < 1.2:
        return person
    top, turn, legs = person["center"][1] + person["half"][1], math.radians(person["yaw"]), 0.2
    return dict(person, center=[person["center"][0] + math.sin(turn) * legs, (top + ground) / 2, person["center"][2] + math.cos(turn) * legs],
                half=[person["half"][0], (top - ground) / 2, person["half"][2] + legs])


def _marks(frames, things, aspect):
    marks = []
    for key, frame in frames.items():
        item, edge = things[key], aspect / 2 - 0.012
        used = [float(frame[0] > -edge), float(frame[1] > -0.488), float(frame[2] < edge), float(frame[3] < 0.488)]
        # People sit and stand in the photographs where the map has them; what is long is mostly cut off or hidden.
        weight = 1.0 if item.get("human") else 0.25 if item["kind"] in ("wall", "opening") or max(item["half"]) > 2 else 0.6
        marks.append((frame, corners(_whole(item) if item.get("human") else item), weight, used))
    return marks


def _misses(view, marks):
    """Mean difference of every frame from what this camera sees, in picture heights."""
    basis, result = axes(view), []
    for frame, points, _, used in marks:
        places = [seen_at(view, basis, p) for p in points]
        guess = (min(p[0] for p in places), min(p[1] for p in places), max(p[0] for p in places), max(p[1] for p in places))
        miss = [min(0.5, abs(g - f)) for g, f, use in zip(guess, frame, used) if use] if min(p[2] for p in places) > 0.05 else [0.5]
        result.append(sum(miss) / len(miss) if miss else None)
    return result


def _search(marks, things, floor, tries):
    """The best cameras for these frames: [(cost, camera)]."""
    middle = [sum(item["center"][k] for item in things) / len(things) for k in range(3)]
    size = max(math.dist(item["center"], middle) for item in things)
    starts = []
    for turn in range(24):
        a = 2 * math.pi * turn / 24
        for near in (0.9, 1.6, 2.6):
            far = near * max(size, 1.5) + 1.0
            for rise in (1.4, 3.5):
                for focal in (0.25, 0.75):
                    eye = [middle[0] - math.sin(a) * far, floor + rise, middle[2] - math.cos(a) * far]
                    view = [*eye, a, math.atan2(middle[1] - eye[1], far), focal]
                    starts.append((sum(e * e for e in _errors(view, marks, floor, 0.08)), view))
    starts.sort(key=lambda item: item[0])
    return sorted((_refine(view, marks, floor, 0.08) for _, view in starts[:tries]), key=lambda item: item[0])


def _turned_away(view, looks, things):
    """How badly the faces fit this camera, 0 to 1."""
    right, _, _ = axes(view)
    total = 0.0
    for key, look in looks.items():
        item = things[key]
        yaw, dx, dz = math.radians(item["yaw"]), view[0] - item["center"][0], view[2] - item["center"][2]
        length = math.hypot(dx, dz) or 1.0
        shown = math.degrees(math.atan2(math.sin(yaw) * right[0] + math.cos(yaw) * right[2], (math.sin(yaw) * dx + math.cos(yaw) * dz) / length))
        wanted = {"camera": 0.0, "right": 90.0, "away": 180.0, "left": -90.0}[look]
        total += min(1.0, max(0.0, abs((shown - wanted + 180) % 360 - 180) - 50) / 80)
    return total / len(looks) if looks else 0.0


def _alike(a, b):
    return a["kind"] == b["kind"] and not a.get("human") and all(abs(p - q) < 0.15 * max(p, q) + 0.02 for p, q in zip(sorted(a["half"]), sorted(b["half"])))


def photographer(frames, things, aspect, floor=0.0, looks=None, walls=()):
    """Where the photo was taken from: (camera, mean error in picture heights, {id in the answer: true id}) or None.

    `frames` are {id: frame in picture heights from the middle}, `things` the map things and people of these ids, `looks` where the people
    face. A model easily takes one person for another and west for east, so the names of people and of like things are checked as well."""
    marks = _marks(frames, things, aspect)
    if sum(1 for mark in marks if sum(mark[3]) >= 2) < 3:
        return None
    people = [key for key in frames if things[key].get("human")]
    orders = list(itertools.permutations(people)) if 2 <= len(people) <= 4 else [tuple(people)]
    best = None
    for order in orders:
        names = {key: key for key in frames}
        names.update(zip(people, order))
        twins = [key for key in frames if key not in people and any(other != key and _alike(things[key], things[other]) for other in things)]
        first = {names[key]: frame for key, frame in frames.items() if key not in twins}
        if len(people) < 3 or sum(1 for mark in _marks(first, things, aspect) if sum(mark[3]) >= 2) < 3:
            first, twins = {names[key]: frame for key, frame in frames.items()}, []
        turned = {names[key]: look for key, look in (looks or {}).items() if key in names}
        for _, view in _search(_marks(first, things, aspect), [things[key] for key in first], floor, 8)[:2]:
            named = dict(names)
            for key in twins:   # which of the like things is it from here?
                free = [other for other in things if (other == key or _alike(things[key], things[other])) and other not in [named[k] for k in twins[:twins.index(key)]]]
                if free:
                    named[key] = min(free, key=lambda other: _misses(view, _marks({other: frames[key]}, things, aspect))[0] or 0.0)
            full = {named[key]: frame for key, frame in frames.items()}
            marks = _marks(full, things, aspect)
            for _ in range(2):
                wrong = [miss for miss in _misses(view, marks) if miss is not None]
                _, view = _refine(view, marks, floor, min(0.12, max(0.01, sorted(wrong)[len(wrong) // 2])))
            keys, misses = list(full), _misses(view, marks)
            sure = [miss for key, miss in zip(keys, misses) if miss is not None and things[key].get("human")]
            rest = sorted(miss for key, miss in zip(keys, misses) if miss is not None and not things[key].get("human"))
            used = sure + rest[:max(3 - len(sure), (len(rest) + 1) // 2)]
            error = sum(used) / len(used) if used else 1.0
            shut = [key for key in full if things[key].get("human") and any(
                (_crossing(wall, (view[0], view[2]), (things[key]["center"][0], things[key]["center"][2]), floor + 1.4) or 0) > 0 for wall in walls)]
            worth = error + 0.15 * len(shut) / max(1, len(sure)) + 0.15 * _turned_away(view, turned, things) + (0.01 if order != tuple(people) else 0.0)
            if best is None or worth < best[0]:
                best = worth, view, error, named
    return best[1:]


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


def locate(item, view, aspect, floor, people, grid, number, fixed=None, ceiling=3.2):
    """One extra thing as a prop of the scene, or None when its place cannot be told."""
    left, top, right, bottom = item["frame"]
    basis = axes(view)
    width, height = right - left, bottom - top
    if width < 0.015 or height < 0.01:
        return None
    sizes = [min(60.0, max(0.05, float(item[name]))) if item[name] > 0 else 0.0 for name in ("width_m", "height_m", "depth_m")]
    focal, yaw = math.exp(view[5]), math.degrees(view[3])
    prop = {"id": f"photo_{number}", "name": str(item["name"])[:60] or "предмет", "about": str(item["look"])[:200], "kind": "prop", "photo": True,
            "far": False, "clear": False, "yaw": round(_snap(yaw + FACES[item["faces"]], grid) % 360, 2)}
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
            depth = (floor + ceiling - view[1]) / up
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
    # Frame and distance are rough, and so is the guess of a size: together they are better than each alone.
    wide, tall = (min(1.3 * size, max(0.75 * size, value)) if size else value for value, size in ((wide, sizes[0]), (tall, sizes[1])))
    tall = min(tall, max(sizes[1], ceiling)) if item["stands"] == "floor" else tall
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


def beyond(prop, item, frames, things, view):
    """How far a thing must at least be because its foot is higher in the picture than the feet of what the map has on the floor."""
    way, need = [prop["center"][0] - view[0], prop["center"][2] - view[2]], 0.0
    length = math.hypot(*way) or 1.0
    way = way[0] / length, way[1] / length
    for key, (_, _, _, low) in frames.items():
        other = things[key]
        small = other.get("human") or other["kind"] not in ("wall", "opening") and max(other["half"]) < 1.5
        if low < 0.485 and item["frame"][3] < low - 0.02 and (small or other["kind"] == "opening" and other["center"][1] - other["half"][1] < 0.3):
            reach = (other["center"][0] - view[0]) * way[0] + (other["center"][2] - view[2]) * way[1] if small else _reach(other, view, way)
            need = max(need, reach + (0.3 if small else 0.5))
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
        prop["half"] = [half * min(k, 1.15) for half in prop["half"]]
        prop["center"] = [view[0] + way[0] * k, low + prop["half"][1], view[2] + way[1] * k]


def settle(found, take, view):
    """Keep what does not repeat the map; move what would stand in a person a little away from the camera."""
    objects = [a for a in take["actors"] if not a["human"] and not a.get("held_by")]
    furniture = [p for p in take["props"] + objects if p["kind"] != "wall" and p["half"][1] > 0.12 and not p.get("photo")]
    people = [dict(a, half=[a["half"][0] + 0.15, a["half"][1], a["half"][2] + 0.15]) for a in take["actors"] if a["human"]]
    kept = []
    for prop in found:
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
            if prop["far"]:
                twin = any(other["far"] and math.dist(other["center"], prop["center"]) < 0.5 * max(*other["half"], *prop["half"]) for other in before)
            else:
                twin = any(not other["far"] and overlap(other, prop) > 0.3 and 0.5 < other["half"][1] / prop["half"][1] < 2 for other in before)
            if not twin and sum(other["far"] == prop["far"] for other in result) < (MAX_FAR if prop["far"] else MAX_EXTRAS):
                result.append(prop)
    return result


def read_answer(answer, width, height):
    """(known, where people face, extra, far) of a model's answer, places in picture heights from the middle of the picture."""
    data = json.loads(answer[answer.index("{"):answer.rindex("}") + 1])

    def point(x, y):
        return (min(1000.0, max(0.0, float(x))) / 1000 - 0.5) * width / height, min(1000.0, max(0.0, float(y))) / 1000 - 0.5

    def frame(values):
        a, b, c, d = values
        (left, top), (right, bottom) = point(a, b), point(c, d)
        if right - left < 0.004 or bottom - top < 0.004:
            raise ValueError("empty frame")
        return [left, top, right, bottom]

    def metres(item, *names):
        return {name: max(0.0, float(item.get(name) or 0)) for name in names}

    def each(name, read):
        for item in data.get(name) or []:
            try:
                yield read(item)
            except (AttributeError, KeyError, TypeError, ValueError):
                continue

    known, looks = {}, {}
    for key, place, face in each("known", lambda item: (str(item["id"]), frame(item["frame"]), item.get("faces"))):
        if key not in known:
            known[key] = place
            if face in FACES:
                looks[key] = face
    extra = each("extra", lambda item: {
        "name": str(item["name"]), "look": str(item.get("look") or ""), "frame": frame(item["frame"]), "seat_of": str(item.get("seat_of") or ""),
        "stands": item["stands"] if item.get("stands") in STANDS else "floor", "base_visible": item.get("base_visible") is not False,
        "faces": item["faces"] if item.get("faces") in FACES else "camera", "at": str(item.get("at") or ""), "behind": str(item.get("behind") or ""),
        **metres(item, "width_m", "height_m", "depth_m")})
    far = each("far", lambda item: {"name": str(item["name"]), "outline": [point(*pair) for pair in item["outline"]]})
    return known, looks, list(extra), [item for item in far if len(item["outline"]) > 1][:MAX_FAR]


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


def _same_frame(a, b):
    wide, high = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    both = max(0.0, wide) * max(0.0, high)
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def _renamed(item, names):
    return dict(item, **{key: names.get(item[key], item[key]) for key in ("at", "behind", "seat_of") if item.get(key)})


def survey(take, photos, sizes, ask, log):
    """What the photographs add: {extras, rows, tall: true heights of map things, gone: map things that a row replaces, lost: numbers of the
    photographs that could not be matched with the map}."""
    people = [a for a in take["actors"] if a["human"]]
    objects = [a for a in take["actors"] if not a["human"] and not a.get("held_by")]
    known = [p for p in take["props"] + objects + take["openings"] if not p.get("photo") and (max(p["half"]) * 2 > 0.4)][:60]
    things = {item["id"]: item for item in known + people}
    floor = min([a["ground"] for a in people if isinstance(a.get("ground"), (int, float))] or [0.0])
    grid = next((p["yaw"] for p in take["props"] if p["kind"] == "wall"), 0.0) % 90
    walls = [dict(solid, owner=p) for p in take["props"] if p["kind"] == "wall" for solid in p["solids"]]
    top = max([p["high"][1] for p in take["props"] if p["kind"] == "wall" and p["high"][1] - floor < 8] or [floor + 3.2]) - floor
    bodies = people or objects or known
    inner = [sum(a["center"][k] for a in bodies) / max(1, len(bodies)) for k in (0, 2)]
    span = max([math.dist(p["center"], (inner[0], floor, inner[1])) + max(p["half"]) for p in take["props"] if max(p["half"]) < 60] or [10.0])
    result = {"extras": [], "rows": [], "tall": {}, "gone": [], "lost": []}
    larger, groups, views, aspects = {}, [], [], [size[0] / size[1] for size in sizes]
    for number, (photo, size) in enumerate(zip(photos, sizes)):
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/{photo[0]};base64,{photo[1]}"}},
                                                 {"type": "text", "text": question(take, known, people)}]}]
        answer = ask(messages, schema([p["id"] for p in known + people], [p["id"] for p in people], [p["id"] for p in known]))
        log(f"survey: {answer}")
        camera = None
        try:
            frames, looks, extra, far = read_answer(answer, *size)
            frames = {key: frame for key, frame in frames.items() if key in things}
            camera = photographer(frames, things, aspects[number], floor, {key: look for key, look in looks.items() if key in frames and things[key].get("human")}, walls)
        except ValueError:
            pass
        if camera is None or camera[1] > FIT:
            log(f"survey: photograph {number + 1} does not fit the map, error {camera[1] if camera else 1:.3f}")
            result["lost"].append(number + 1)
            views.append(None)
            continue
        view, error, names = camera
        views.append(view)
        log("survey: camera " + ", ".join(f"{v:.2f}" for v in view) + f", error {error:.3f}" + "".join(f", {a} is {b}" for a, b in names.items() if a != b))
        frames, aspect = {names[key]: frame for key, frame in frames.items()}, aspects[number]
        extra = [_renamed(item, names) for item in extra if item["height_m"] == 0 or item["height_m"] > 0.06]
        listed = [frame for key, frame in frames.items() if not things[key].get("human") and things[key]["kind"] not in ("wall", "opening")]
        seated = {}
        for person in people:
            for thing in take["props"] + objects:
                if thing["kind"] != "wall" and max(thing["half"]) < 1.5 and 2 * thing["half"][1] > 0.12 and overlap(dict(person, center=[person["center"][0], thing["center"][1], person["center"][2]]), thing) > 0.3:
                    seated[person["id"]] = thing
        for item in extra:   # a seat is often only a flat block on the map
            seat = seated.get(item["seat_of"])
            if seat and 1.4 * 2 * seat["half"][1] < item["height_m"] < 2.2:
                low = seat["center"][1] - seat["half"][1]
                result["tall"].setdefault(seat["id"], [round(low, 2), round(low + item["height_m"], 2)])
        # What the plan has is not new: the same frame, or one more chair for somebody who has one.
        extra = [item for item in extra if item["seat_of"] not in seated and not any(_same_frame(item["frame"], frame) > 0.5 for frame in listed)]
        for key, frame in frames.items():   # a small box on the map, something long in the photograph
            item = things[key]
            if item["kind"] == "prop" and max(item["half"]) < 1.5 and not any(overlap(item, person) > 0 for person in people):
                places = [seen_at(view, axes(view), point) for point in corners(item)]
                if min(place[2] for place in places) > 0.3:
                    wide, high = (max(place[k] for place in places) - min(place[k] for place in places) for k in (0, 1))
                    if (frame[2] - frame[0]) * (frame[3] - frame[1]) > 4 * wide * high and frame[2] - frame[0] > 1.6 * wide:
                        entry = larger.setdefault(key, {"edges": {}, "pieces": []})
                        entry["pieces"] += [piece for piece in extra if piece["at"] == key]
                        for edge, _ in long_edges(take, known, inner):   # along which edge does the photograph show it?
                            box = framed(edge, view, aspect)
                            if box:
                                a, b, c, d = ((box[0] / 1000 - 0.5) * aspect, box[1] / 1000 - 0.5, (box[2] / 1000 - 0.5) * aspect, box[3] / 1000 - 0.5)
                                share = max(0.0, min(c, frame[2]) - max(a, frame[0])) / max(1e-3, c - a) * max(0.0, min(d, frame[3]) - max(b, frame[1])) / max(1e-3, d - b)
                                entry["edges"][edge["id"]] = max(share, entry["edges"].get(edge["id"], 0.0))
        found, places = [], dict(things)
        for index, item in enumerate(extra):
            prop = locate(item, view, aspect, floor, {p["id"]: p for p in people}, grid, 0, things, top)
            found.append(prop)
            if prop:
                places[index] = prop
        shown = {**frames, **{index: item["frame"] for index, item in enumerate(extra)}}
        for index, (prop, item) in enumerate(zip(found, extra)):
            if prop and not (prop["overhead"] or prop["seat"] or prop.get("at")):
                hidden = {} if item["base_visible"] else {key: frame for key, frame in shown.items() if key != index}
                push(prop, view, max(behind(prop, item, hidden, places, view), beyond(prop, item, frames, things, view)), walls, floor)
        groups.append(settle([prop for prop in found if prop], take, view) + scenery.distance(far, view, axes(view), floor, span, aspect / 2))
        for key, height in grown(frames, things, view).items():
            low = things[key]["center"][1] - things[key]["half"][1]
            result["tall"][key] = max([round(low, 2), round(low + height, 2)], result["tall"].get(key, [0, 0]), key=lambda pair: pair[1])
    answers = ask_edges(take, photos, known, people, views, inner, aspects, ask, log)
    for key, entry in larger.items():   # the edges were asked about, but this one was overlooked
        spot, pieces = (things[key]["center"][0], things[key]["center"][2]), entry["pieces"]
        near = [(share, edge) for edge, share in entry["edges"].items() if share > 0.6 and scenery.nearest(things[edge], spot)[0] < 1.2 + min(things[key]["half"][0], things[key]["half"][2])]
        edge = max(near)[1] if near else None
        if edge and not any(answer.get("rows") for name, answer in answers.items() if name == edge or any(key in (row.get("replaces") or []) for row in answer.get("rows") or [] if isinstance(row, dict))):
            high = 2 * things[key]["half"][1]
            plants = [{"look": piece["look"] or piece["name"], "width_m": min(2.2, piece["width_m"]), "height_m": min(3.0, piece["height_m"])} for piece in pieces if piece["height_m"] > 0][:2]
            answers[edge] = dict(answers.get(edge, {}), rows=[{"name": things[key]["name"], "look": f"{things[key]['name']}, much longer than on the plan", "beyond": False, "whole": True,
                                                               "base_m": 0.7 * high, "depth_m": 2 * min(things[key]["half"][0], things[key]["half"][2]), "regular": not plants, "replaces": [key],
                                                               "kinds": plants + [{"look": f"what stands or grows in it: {things[key]['name']}", "width_m": high, "height_m": high}]}])
    rows, tall, result["gone"] = edge_rows(answers, take, known, people, inner, floor, grid)
    result["rows"], result["extras"] = scenery.join(rows), merge(groups)
    result["tall"].update(tall)
    return result
