"""What frames a place: stretches that run along its edges, and the outline of the distance.

A planter along a whole terrace, a hedge, a colonnade, a shelf along a wall: one entry of the survey is the whole stretch, its
few kinds of pieces are modelled once and set side by side. The distance is traced from the photograph as a silhouette and hung
where the camera of the photograph saw it. Standard library only.
"""

import math
import random

FAR_M, MAX_PIECES, MIN_SPAN, READABLE = 110.0, 36, 0.6, 0.07


def _level(x, z):
    length = math.hypot(x, z) or 1.0
    return x / length, z / length


def _aimed(view, basis, x, y):
    right, up, forward = basis
    focal = math.exp(view[5])
    return [f + r * x / focal - u * y / focal for r, u, f in zip(right, up, forward)]


# --- stretches --------------------------------------------------------------------------------------------------------
def _host_line(host, inner):
    """(middle, direction along, direction inwards, half length, half thickness) of something long."""
    c, s = math.cos(math.radians(host["yaw"])), math.sin(math.radians(host["yaw"]))
    wide = host["half"][0] >= host["half"][2]
    along, across = ((c, -s), (s, c)) if wide else ((s, c), (c, -s))
    middle = host["center"][0], host["center"][2]
    if (inner[0] - middle[0]) * across[0] + (inner[1] - middle[1]) * across[1] < 0:
        across = -across[0], -across[1]
    along = across[1], -across[0]   # the x axis of a box whose front looks inwards
    return middle, along, across, max(host["half"][0], host["half"][2]), min(host["half"][0], host["half"][2])


def nearest(item, place):
    """(distance of a place from the long face of a thing, the level direction from the thing towards it)."""
    middle, along, across, half, thick = _host_line(item, place)
    x, z = place[0] - middle[0], place[1] - middle[1]
    over = max(0.0, abs(x * along[0] + z * along[1]) - half)
    return math.hypot(over, max(0.0, x * across[0] + z * across[1] - thick)), across


def _ground_line(foot, view, basis, floor, inner, grid):
    """The same for a stretch that stands free: its foot in the photograph, on the floor."""
    ends = []
    for x, y in (foot[:2], foot[2:]):
        ray = _aimed(view, basis, x, y)
        if ray[1] > -0.03:
            return None
        far = (floor - view[1]) / ray[1]
        ends.append((view[0] + ray[0] * far, view[2] + ray[2] * far))
    (ax, az), (bx, bz) = ends
    length = math.hypot(bx - ax, bz - az)
    if not 1.0 < length < 60:
        return None
    yaw = math.degrees(math.atan2(-(bz - az), bx - ax))
    straight = grid + 90 * round((yaw - grid) / 90)
    host = {"yaw": straight if abs(yaw - straight) < 14 else yaw, "half": [length / 2, 1, 0.0], "center": [(ax + bx) / 2, 0, (az + bz) / 2]}
    return _host_line(host, inner)


def _extent(foot, view, basis, aspect, middle, along, across, half):
    """From where to where the stretch runs along its host; the whole host when the photograph does not tell."""
    marks = []
    for x, y in (foot[:2], foot[2:]):
        ray = _aimed(view, basis, x, y)
        speed = ray[0] * across[0] + ray[2] * across[1]
        gap = (middle[0] - view[0]) * across[0] + (middle[1] - view[2]) * across[1]
        far = gap / speed if abs(speed) > 1e-6 else -1.0
        open_end = far <= 0 or abs(x) > aspect / 2 - 0.015 or abs(y) > 0.485
        spot = (view[0] + ray[0] * far, view[2] + ray[2] * far) if far > 0 else (view[0], view[2])
        marks.append(((spot[0] - middle[0]) * along[0] + (spot[1] - middle[1]) * along[1], open_end))
    (a, open_a), (b, open_b) = sorted(marks)
    a, b = -half if open_a else max(-half, a), half if open_b else min(half, b)
    return (a, b) if b - a > max(1.0, 0.25 * half) else (-half, half)


def _shadow(thing, middle, along, across):
    """Interval of a thing along the host and its distance from it."""
    c, s = math.cos(math.radians(thing["yaw"])), math.sin(math.radians(thing["yaw"]))
    points = [(thing["center"][0] + a * thing["half"][0] * c + d * thing["half"][2] * s - middle[0],
               thing["center"][2] - a * thing["half"][0] * s + d * thing["half"][2] * c - middle[1]) for a in (-1, 1) for d in (-1, 1)]
    on, off = ([x * way[0] + z * way[1] for x, z in points] for way in (along, across))
    return min(on), max(on), min(off), max(off)


def stretch(item, view, basis, aspect, floor, things, inner, grid, bodies, doors):
    """One row of the survey as a prop of the scene, or None. `bodies` stay where they are, `doors` stay open."""
    host = things.get(item["along"])
    long = host is not None and max(host["half"][0], host["half"][2]) > 0.75 and min(host["half"][0], host["half"][2]) < 0.35 * max(host["half"][0], host["half"][2])
    line = _host_line(host, inner) if long else _ground_line(item["foot"], view, basis, floor, inner, grid)
    if line is None:
        return None
    middle, along, across, half, thick = line
    beyond = item["beyond"] if long else True
    start, end = -half, half
    if long and item.get("part"):
        x, z, length = item["part"]
        at, length = (x - middle[0]) * along[0] + (z - middle[1]) * along[1], min(2 * half, max(1.0, length))
        at = min(half - length / 2, max(length / 2 - half, at))
        start, end = at - length / 2, at + length / 2
    elif long and item["foot"]:
        start, end = _extent(item["foot"], view, basis, aspect, middle, along, across, half)
    side, deep = (-1 if beyond else 1), min(4.0, max(0.25, item["depth_m"] or 0.8))
    blocks = []
    for body in bodies:
        if body["id"] == item["along"] or body["center"][1] - body["half"][1] > floor + 2.2 or body["half"][1] < 0.12:
            continue
        a, b, near, far = _shadow(body, middle, along, across)
        near, far = (near, far) if side > 0 else (-far, -near)
        if far > thick + 0.05 and b > start and a < end:
            blocks.append((a, b, near - thick))
    roomy = [gap - 0.05 for _, _, gap in blocks if gap > 0.5]
    deep = min([deep, *roomy])   # it may be narrower than it looks, but people and their chairs keep their places
    cuts = [(a - 0.1, b + 0.1) for a, b, gap in blocks if gap < deep]
    for door in doors:
        a, b, near, far = _shadow(door, middle, along, across)
        if near < 0.4 and far > -0.4 and door["center"][1] - door["half"][1] < floor + 0.5:
            cuts.append((a - 0.1, b + 0.1))
    spans = [(start, end)]
    for a, b in cuts:
        spans = [piece for low, high in spans for piece in ((low, min(high, a)), (max(low, b), high)) if piece[1] - piece[0] > 1e-6]
    spans = [(a, b) for a, b in spans if b - a >= MIN_SPAN]
    if not spans:
        return None
    start, end = spans[0][0], spans[-1][1]
    for a, b in spans:
        start, end = min(start, a), max(end, b)
    centre, away = (start + end) / 2, side * (thick + 0.02 + deep / 2)
    base = min(1.5, max(0.0, item["base_m"]))
    kinds = [dict(kind, width_m=min(6.0, max(0.1, kind["width_m"] or kind["height_m"] * 0.7)), height_m=min(12.0, max(0.1, kind["height_m"]))) for kind in item["kinds"]]
    tall = max([base, *(base * 0.9 + kind["height_m"] for kind in kinds)])
    if tall < 0.1 or not kinds and base < 0.2:
        return None
    return {"id": "", "name": item["name"][:60] or "ряд", "about": item["look"][:200], "kind": "prop", "photo": True, "far": False, "clear": False, "overhead": False,
            "seat": "", "at": item["along"] if long else "", "yaw": round(math.degrees(math.atan2(across[0], across[1])) % 360, 2), "half": [(end - start) / 2, tall / 2, deep / 2],
            "center": [middle[0] + along[0] * centre + across[0] * away, floor + tall / 2, middle[1] + along[1] * centre + across[1] * away],
            "row": {"spans": [[round(a - centre, 3), round(b - centre, 3)] for a, b in spans], "base": base, "regular": item["regular"], "kinds": kinds}}


def kinds(prop):
    """The pieces of a stretch as things to be modelled, each once."""
    return [{"id": f"{prop['id']}_{n + 1}", "form": f"{prop['name']}|{n + 1}", "name": f"{prop['name']}: {kind['look'][:60]}", "about": f"one piece of it: {kind['look']}", "kind": "prop",
             "center": prop["center"], "yaw": prop["yaw"], "half": [kind["width_m"] / 2, kind["height_m"] / 2, min(kind["width_m"], 2 * prop["half"][2]) / 2]}
            for n, kind in enumerate(prop["row"]["kinds"])]


def spare(prop, actors):
    """Open a stretch where somebody of this take stands or sits in it."""
    across, along = [(math.sin(math.radians(prop["yaw"])), math.cos(math.radians(prop["yaw"]))), (math.cos(math.radians(prop["yaw"])), -math.sin(math.radians(prop["yaw"])))]
    for actor in actors:
        a, b, near, far = _shadow(actor, (prop["center"][0], prop["center"][2]), along, across)
        if near < prop["half"][2] and far > -prop["half"][2]:
            pieces = [piece for low, high in prop["row"]["spans"] for piece in ([low, min(high, a - 0.15)], [max(low, b + 0.15), high])]
            prop["row"]["spans"] = [[low, high] for low, high in pieces if high - low >= MIN_SPAN]


def assemble(prop, models, build):
    """Set the modelled pieces side by side: fills the mesh and the solids of a stretch. False when there is nothing to show."""
    row, chance = prop["row"], random.Random(prop["id"])
    low, deep, base = -prop["half"][1], 2 * prop["half"][2], row["base"]
    points, triangles, solids = [], [], []

    def put(mesh, x, y, z, turn=0.0):
        first, c, s = len(points), math.cos(turn), math.sin(turn)
        points.extend([x + p[0] * c + p[2] * s, y + p[1], z + p[2] * c - p[0] * s] for p in mesh[0])
        triangles.extend([n + first for n in face] for face in mesh[1])

    usable = [(kind, model) for kind, model in zip(row["kinds"], models) if model and model["parts"]]
    for start, end in row["spans"]:
        long = end - start
        if base > 0.03:
            size = [long, base, deep]
            put(build([{"shape": "box", "x": 0.5, "y": 0.5, "z": 0.5, "w": 1, "h": 1, "d": 1, "round": 0.3}], size), (start + end) / 2, low + base / 2, 0.0)
            solids.append(([(start + end) / 2, low + base / 2, 0.0], [long / 2, base / 2, deep / 2]))
        if not usable:
            continue
        step = sum(kind["width_m"] for kind, _ in usable) / len(usable) * (1.0 if row["regular"] else 0.75)
        count = max(1, min(MAX_PIECES, round(long / step)))
        for n in range(count):
            kind, model = usable[n % len(usable)]
            wide, tall, turn, off = kind["width_m"], kind["height_m"], 0.0, 0.0
            if not row["regular"]:   # nothing that grows stands like soldiers
                tall *= 0.75 + 0.25 * chance.random()
                wide *= 0.85 + 0.3 * chance.random()
                turn, off = 2 * math.pi * chance.random(), 0.25 * deep * (chance.random() - 0.5)
            wide = min(wide, 1.15 * long)
            put(build(model["parts"], [wide, tall, wide if not row["regular"] else min(wide, deep)]),
                start + long * (n + 0.5) / count, low + base * 0.9 * (base > 0.03) + tall / 2, off, turn)
        high = 0.55 * sum(kind["height_m"] for kind, _ in usable) / len(usable)
        solids.append(([(start + end) / 2, low + base + high / 2, 0.0], [long / 2, high / 2, 0.3 * deep]))
    if not points:
        return False
    c, s = math.cos(math.radians(prop["yaw"])), math.sin(math.radians(prop["yaw"]))
    world = lambda p: [round(prop["center"][0] + p[0] * c + p[2] * s, 4), round(prop["center"][1] + p[1], 4), round(prop["center"][2] - p[0] * s + p[2] * c, 4)]
    prop["mesh"], prop["sculpted"] = {"v": [world(p) for p in points], "t": triangles}, True
    prop["solids"] = [{"shape": "box", "yaw": prop["yaw"], "center": world(middle), "half": half} for middle, half in solids]
    prop["low"], prop["high"] = ([f(p[k] for p in prop["mesh"]["v"]) for k in range(3)] for f in (min, max))
    return True


def join(rows):
    """Stretches of several photographs: pieces along one edge become one stretch, as long as all of them together."""
    result = []
    for prop in sorted(rows, key=lambda p: -p["half"][0]):
        c, s = math.cos(math.radians(prop["yaw"])), math.sin(math.radians(prop["yaw"]))
        for other in result:
            x, z = prop["center"][0] - other["center"][0], prop["center"][2] - other["center"][2]
            along, aside = x * c - z * s, abs(x * s + z * c)
            if abs((other["yaw"] - prop["yaw"] + 180) % 360 - 180) > 15 or aside > other["half"][2] + prop["half"][2]:
                continue
            same = prop["at"] and prop["at"] == other["at"]
            if abs(along) > (1.0 if same else 0.6) * (other["half"][0] + prop["half"][0]) + (2.0 if same else 0.0):
                continue
            spans = []
            for a, b in sorted([*other["row"]["spans"], *([a + along, b + along] for a, b in prop["row"]["spans"])]):
                if spans and a < spans[-1][1] + 0.3:
                    spans[-1][1] = max(spans[-1][1], b)
                else:
                    spans.append([a, b])
            shift = (spans[0][0] + spans[-1][1]) / 2
            other["row"]["spans"] = [[round(a - shift, 3), round(b - shift, 3)] for a, b in spans]
            other["center"] = [other["center"][0] + c * shift, other["center"][1], other["center"][2] - s * shift]
            other["half"] = [(spans[-1][1] - spans[0][0]) / 2, *other["half"][1:]]
            break
        else:
            result.append(prop)
    return result


# --- the distance -----------------------------------------------------------------------------------------------------
def _profile(outline):
    """Upper edge of a traced shape as (x, y) from left to right, y downwards; upright walls of towers stay upright."""
    places = sorted({round(x + d, 5) for x, _ in outline for d in (-0.0004, 0.0004)})
    edge = []
    for x in places:
        heights = []
        for (ax, ay), (bx, by) in zip(outline, outline[1:]):
            if min(ax, bx) <= x <= max(ax, bx) and ax != bx:
                heights.append(ay + (by - ay) * (x - ax) / (bx - ax))
        if heights:
            edge.append((x, min(heights)))
    return edge


def distance(items, view, basis, floor, span, wide=0.88):
    """Traced silhouettes as props: seen from the camera of the photograph they lie exactly on it. `wide` is half the width of the photograph."""
    result = []
    for number, item in enumerate(sorted(items, key=lambda entry: -min(y for _, y in entry["outline"]))):   # what is lower was seen, so it stands in front
        edge, bottom = _profile(item["outline"]), max(y for _, y in item["outline"])
        if len(edge) < 2 or edge[-1][0] - edge[0][0] < 0.01:
            continue
        # A landmark comes down on both sides or runs out of the picture; the line of the horizon does neither.
        tall = bottom - min(y for _, y in edge)
        if tall < 0.05 and any(bottom - y > 0.4 * tall and abs(x) < wide - 0.02 for x, y in (item["outline"][0], item["outline"][-1])):
            continue
        far, points, triangles = max(FAR_M, 2.5 * span) * (1 + 0.13 * number), [], []
        focal = math.exp(view[5])
        grow = min(2.0, max(1.0, READABLE / max(tall, 1e-3)))   # small landmarks stay readable without their colour
        edge = [(x, bottom - (bottom - y) * grow) for x, y in edge]
        for back in (1.0, 1.05):
            for x, y in edge:
                ray = _aimed(view, basis, x, y)
                high = max(view[1] + ray[1] * far, floor + (bottom - y) / focal * far, floor + 0.3)   # what lies below the horizon is lifted onto the ground
                points += [[view[0] + ray[0] * far * back, floor - 1.0, view[2] + ray[2] * far * back], [view[0] + ray[0] * far * back, high, view[2] + ray[2] * far * back]]
        count = len(edge)
        for n in range(count - 1):
            a, b = 2 * n, 2 * count + 2 * n
            for p, q, r, t in ((a, a + 1, a + 3, a + 2), (a + 1, b + 1, b + 3, a + 3)):
                triangles += [[p, q, r], [p, r, t], [p, r, q], [p, t, r]]   # from both sides
        low, high = ([f(p[k] for p in points) for k in range(3)] for f in (min, max))
        result.append({"id": "", "name": item["name"][:60] or "даль", "about": "", "kind": "prop", "photo": True, "far": True, "layer": number, "clear": False, "overhead": False, "seat": "", "yaw": 0.0,
                       "center": [(a + b) / 2 for a, b in zip(low, high)], "half": [(b - a) / 2 for a, b in zip(low, high)], "low": low, "high": high, "solids": [],
                       "mesh": {"v": [[round(v, 3) for v in p] for p in points], "t": triangles}, "sculpted": True})
    return result
