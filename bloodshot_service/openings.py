"""Doors, windows and passages of the map are holes in its walls: to look through, to walk through, to light the picture."""

import math

import breaking


def box(solid):
    """Triangles of one upright box of the scene."""
    slab_x, slab_z = _axes(solid)
    c, (hx, hy, hz) = solid["center"], solid["half"]
    points = [[c[0] + a * hx * slab_x[0] + d * hz * slab_z[0], c[1] + b * hy, c[2] + a * hx * slab_x[1] + d * hz * slab_z[1]]
              for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)]
    return points, [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]


def _axes(solid):
    c, s = math.cos(math.radians(solid["yaw"])), math.sin(math.radians(solid["yaw"]))
    return (c, -s), (s, c)


def meshes(solids):
    points, triangles = [], []
    for solid in solids:
        v, t = box(solid)
        t = breaking.outward({"v": v, "t": t})["t"]
        triangles += [[n + len(points) for n in face] for face in t]
        points += v
    return {"v": [[round(x, 4) for x in p] for p in points], "t": triangles}


def _hole(slab, opening):
    """The rectangle (along from, to, up from, to) an opening takes out of a slab, or None when it is somewhere else."""
    u, w, n = breaking.local(slab, opening["center"])
    x, z = _axes(opening)
    hx, hy, hz = opening["half"]
    reach = lambda way: abs(x[0] * way[0] + x[1] * way[2]) * hx + abs(z[0] * way[0] + z[1] * way[2]) * hz
    if abs(n) > slab["hn"] + reach(slab["n"]) + 0.1:
        return None
    side = reach(slab["u"])
    hole = max(-slab["hu"], u - side), min(slab["hu"], u + side), max(-slab["hw"], w - hy), min(slab["hw"], w + hy)
    return hole if hole[1] - hole[0] > 0.1 and hole[3] - hole[2] > 0.1 else None


def _rest(slab, holes):
    """Rectangles of the slab outside all holes, joined along the wall where they are alike."""
    us = sorted({-slab["hu"], slab["hu"], *(h[0] for h in holes), *(h[1] for h in holes)})
    result = []
    for a, b in zip(us, us[1:]):
        if b - a < 0.01:
            continue
        middle, free, low = (a + b) / 2, [], -slab["hw"]
        for hole in sorted((h for h in holes if h[0] < middle < h[1]), key=lambda h: h[2]):
            if hole[2] - low > 0.02:
                free.append((low, hole[2]))
            low = max(low, hole[3])
        if slab["hw"] - low > 0.02:
            free.append((low, slab["hw"]))
        if result and result[-1][2] == free:
            result[-1][1] = b
        else:
            result.append([a, b, free])
    return [(a, b, low, high) for a, b, free in result for low, high in free]


def carve(take):
    """Cut the openings of the map out of its walls, as solids and as the picture."""
    for prop in take["props"]:
        if prop["kind"] != "wall":
            continue
        solids, cut = [], False
        for solid in prop["solids"]:
            slab = breaking.frame(solid) if solid["shape"] == "box" else None
            holes = [hole for hole in (_hole(slab, opening) for opening in take["openings"]) if hole] if slab else []
            if not holes:
                solids.append(solid)
                continue
            cut, along = True, solid["half"][0] >= solid["half"][2]
            for a, b, low, high in _rest(slab, holes):
                u, w = (a + b) / 2, (low + high) / 2
                center = [slab["c"][0] + u * slab["u"][0], slab["c"][1] + w, slab["c"][2] + u * slab["u"][2]]
                half = [(b - a) / 2, (high - low) / 2, slab["hn"]] if along else [slab["hn"], (high - low) / 2, (b - a) / 2]
                solids.append({"shape": "box", "center": [round(x, 4) for x in center], "half": half, "yaw": solid["yaw"]})
        if cut:
            prop["solids"], prop["mesh"], prop["carved"] = solids, meshes(solids), True
