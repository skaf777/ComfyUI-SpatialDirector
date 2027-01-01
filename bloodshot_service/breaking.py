"""Walls that break where they are hit: uneven pieces, a hole with a torn edge, things on the wall torn off. No packages."""

import math
import random

THICKEST_M = 1.2


def frame(solid):
    """Axes of an upright slab: along it, up, across it; with its half sizes. None when it is not a slab."""
    hx, hy, hz = solid["half"]
    if min(hx, hz) * 2 > THICKEST_M:
        return None
    c, s = math.cos(math.radians(solid["yaw"])), math.sin(math.radians(solid["yaw"]))
    side, front = (c, 0.0, -s), (s, 0.0, c)
    along = side if hx >= hz else front
    return {"c": solid["center"], "u": along, "n": (-along[2], 0.0, along[0]), "hu": max(hx, hz), "hw": hy, "hn": min(hx, hz)}


def local(slab, point):
    d = [p - q for p, q in zip(point, slab["c"])]
    return d[0] * slab["u"][0] + d[2] * slab["u"][2], d[1], d[0] * slab["n"][0] + d[2] * slab["n"][2]


def _world(slab, u, w, n):
    return [slab["c"][0] + u * slab["u"][0] + n * slab["n"][0], slab["c"][1] + w, slab["c"][2] + u * slab["u"][2] + n * slab["n"][2]]


def _cell(seed, seeds, hu, hw):
    """The part of the slab that is nearer to this seed than to any other."""
    shape = [(-hu, -hw), (hu, -hw), (hu, hw), (-hu, hw)]
    for other in seeds:
        if other is seed:
            continue
        a, b = other[0] - seed[0], other[1] - seed[1]
        limit = (other[0] ** 2 + other[1] ** 2 - seed[0] ** 2 - seed[1] ** 2) / 2
        out = []
        for p, q in zip(shape, shape[1:] + shape[:1]):
            dp, dq = a * p[0] + b * p[1] - limit, a * q[0] + b * q[1] - limit
            if dp <= 0:
                out.append(p)
            if (dp < 0 < dq) or (dq < 0 < dp):
                f = dp / (dp - dq)
                out.append((p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f))
        shape = out
        if len(shape) < 3:
            return []
    return shape


def _prism(slab, shape, origin=None):
    """Triangles of an extruded cell, in world axes, around `origin` when it is given."""
    o = origin or (0.0, 0.0, 0.0)
    # (along, up, across) is left-handed when across = (-uz, 0, ux), so the front face runs backwards.
    points = [[a - b for a, b in zip(_world(slab, u, w, n), o)] for n in (-slab["hn"], slab["hn"]) for u, w in shape]
    k, triangles = len(shape), []
    for i in range(1, k - 1):
        triangles += [[0, i, i + 1], [k, k + i + 1, k + i]]
    for i in range(k):
        j = (i + 1) % k
        triangles += [[i, k + i, k + j], [i, k + j, j]]
    return points, triangles


def outward(mesh):
    """Turn every triangle of a closed mesh to the outside (signed volume decides)."""
    v, volume = mesh["v"], 0.0
    for a, b, c in mesh["t"]:
        p, q, r = v[a], v[b], v[c]
        volume += p[0] * (q[1] * r[2] - q[2] * r[1]) + p[1] * (q[2] * r[0] - q[0] * r[2]) + p[2] * (q[0] * r[1] - q[1] * r[0])
    return mesh if volume >= 0 else {"v": v, "t": [[a, c, b] for a, b, c in mesh["t"]]}


def _flight(rng, slab, way, push, near, offset):
    """Starting speed, turning axis and turn of a piece; it always comes to lie flat."""
    speed = push * (1.15 - 0.6 * near) * rng.uniform(0.65, 1.2)
    spread = 1.8 * rng.uniform(0.3, 1.0)
    v = [way[0] * speed + slab["u"][0] * offset[0] * spread, 0.6 + 2.2 * rng.random() * (1 - 0.5 * near) + 0.8 * offset[1],
         way[2] * speed + slab["u"][2] * offset[0] * spread]
    forward = 1.0 if way[0] * slab["n"][0] + way[2] * slab["n"][2] > 0 else -1.0
    tilt = rng.uniform(-0.25, 0.25)
    axis = [slab["u"][0] + slab["n"][0] * tilt, 0.0, slab["u"][2] + slab["n"][2] * tilt]
    length = math.hypot(axis[0], axis[2])
    return v, [x / length for x in axis], forward * (rng.choice((0, 1, 1, 2)) + 0.5) * math.pi


def shatter(solid, middle, radius, way, push, when, tone, seed):
    """Break a slab. `middle` and `radius` describe the hole (along, up); `way` is the direction of the blow.
    Returns the flying pieces, the mesh that stays, and the boxes of what stays."""
    slab, rng = frame(solid), random.Random(seed)
    hu, hw = slab["hu"], slab["hw"]
    (u0, w0), (ru, rw) = middle, radius
    size = max(0.14, min(0.5, math.sqrt(ru * rw) * 0.34))
    seeds = []

    def add(u, w, gap):
        if abs(u) < hu and abs(w) < hw and all((u - a) ** 2 + (w - b) ** 2 > gap * gap for a, b in seeds):
            seeds.append((u, w))

    for _ in range(900):   # fine near the blow, coarser towards the rim
        angle, r = rng.uniform(0, 2 * math.pi), math.sqrt(rng.random()) * 1.45
        add(u0 + ru * r * math.cos(angle), w0 + rw * r * math.sin(angle), size * (0.55 + 0.5 * r))
    wide = max(size * 2.4, math.sqrt(hu * hw) * 0.28)
    for _ in range(500):
        add(rng.uniform(-hu, hu), rng.uniform(-hw, hw), wide)
    if len(seeds) < 2:
        seeds = [(-hu / 2, 0.0), (hu / 2, 0.0)]
    pieces, stay, box = [], {"v": [], "t": []}, [1e9, -1e9, 1e9, -1e9]
    for item in seeds:
        shape = _cell(item, seeds, hu, hw)
        if not shape:
            continue
        far = math.hypot((item[0] - u0) / ru, (item[1] - w0) / rw)
        if far * rng.uniform(0.9, 1.12) > 1.0:
            points, triangles = _prism(slab, shape)
            first = len(stay["v"])
            stay["v"] += points
            middle_point = _world(slab, item[0], item[1], 0.0)
            turned = outward({"v": [[a - b for a, b in zip(p, middle_point)] for p in points], "t": triangles})["t"]
            stay["t"] += [[n + first for n in t] for t in turned]
            continue
        cu, cw = sum(p[0] for p in shape) / len(shape), sum(p[1] for p in shape) / len(shape)
        box = [min(box[0], *(p[0] for p in shape)), max(box[1], *(p[0] for p in shape)),
               min(box[2], *(p[1] for p in shape)), max(box[3], *(p[1] for p in shape))]
        center = _world(slab, cu, cw, 0.0)
        points, triangles = _prism(slab, shape, center)
        near = min(1.0, far)
        v, axis, turn = _flight(rng, slab, way, push, near, ((cu - u0) / ru, (cw - w0) / rw))
        pieces.append({"mesh": outward({"v": points, "t": triangles}), "tone": tone, "center": center, "v": v, "axis": axis, "turn": turn,
                       "rest": slab["hn"] + rng.random() * 0.06, "from": when, "free": when + 0.10 * near * rng.random()})
    for _ in range(26):   # crumbs thrown ahead of the big pieces
        half = [rng.uniform(0.012, 0.045) * max(1.0, size / 0.25) for _ in range(3)]
        angle, r = rng.uniform(0, 2 * math.pi), rng.random() * 0.8
        offset = r * math.cos(angle), r * math.sin(angle)
        u, w = max(-hu, min(hu, u0 + ru * offset[0])), max(-hw, min(hw, w0 + rw * offset[1]))
        v, axis, turn = _flight(rng, slab, way, push * 1.25, r * 0.5, offset)
        pieces.append({"mesh": _block(half), "tone": tone, "center": _world(slab, u, w, 0.0), "v": v, "axis": axis, "turn": turn * 2,
                       "rest": half[1], "from": when, "free": when})
    return pieces, stay, _around(solid, slab, box, hu, hw)


def _block(half):
    v = [[x * half[0], y * half[1], z * half[2]] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    t = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return outward({"v": v, "t": t})


def _around(solid, slab, box, hu, hw):
    """Solid boxes left, right, above and below the hole."""
    u0, u1, w0, w1 = box
    result = []
    for a, b, c, d in ((-hu, u0, -hw, hw), (u1, hu, -hw, hw), (u0, u1, w1, hw), (u0, u1, -hw, w0)):
        if b - a > 0.02 and d - c > 0.02:
            half = [(b - a) / 2, (d - c) / 2, slab["hn"]] if solid["half"][0] >= solid["half"][2] else [slab["hn"], (d - c) / 2, (b - a) / 2]
            result.append({"shape": "box", "center": _world(slab, (a + b) / 2, (c + d) / 2, 0.0), "half": half, "yaw": solid["yaw"]})
    return result


def tear_off(prop, slab, middle, radius, way, push, when, tone, seed):
    """A small thing that was fixed to the broken part flies off whole."""
    rng, u, w = random.Random(seed), *local(slab, prop["center"])[:2]
    offset = (u - middle[0]) / radius[0], (w - middle[1]) / radius[1]
    v, axis, turn = _flight(rng, slab, way, push, min(1.0, math.hypot(*offset)), offset)
    points = [[a - b for a, b in zip(p, prop["center"])] for p in prop["mesh"]["v"]]
    return {"mesh": {"v": points, "t": prop["mesh"]["t"]}, "tone": tone, "center": list(prop["center"]), "v": v, "axis": axis, "turn": turn,
            "rest": min(prop["half"]) + 0.02, "from": when, "free": when}


def fixed_to(props, solid, prop_id):
    """Small things that hang on a slab or stand within a hand's breadth of it."""
    slab, result = frame(solid), []
    for prop in props:
        if prop["id"] == prop_id or prop["kind"] == "wall" or sorted(prop["half"])[1] > 0.6 or max(prop["half"]) > 1.0:
            continue
        u, w, n = local(slab, prop["center"])
        if abs(u) <= slab["hu"] and abs(w) <= slab["hw"] and abs(n) <= slab["hn"] + 0.15:
            result.append(prop)
    return result
