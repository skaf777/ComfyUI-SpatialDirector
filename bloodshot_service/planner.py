"""Turn a scenario into the numbers `action_previs` reads: free routes, thrust, cameras. Standard library only."""

import heapq
import math

import breaking

MOVES = {"still": 0, "fly": 1, "drive": 2, "walk": 3}
BODIES = {"block": 0, "ship": 1, "car": 2, "person": 3}
TURN_LENGTHS = {"sharp": 2.1, "normal": 3.8, "heavy": 6.4}   # turning radius in body lengths
ANGLES = {"follow": 180.0, "front": 12.0, "side": 90.0, "orbit": 150.0}
NEVER = 1.0e9
END = 424242


class PlanError(ValueError):
    """The scenario cannot be performed; the text goes back to the language model."""


def _number(value):
    """A number the language model wrote as text is still that number."""
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def _finite(value, fallback, low, high):
    value = _number(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        value = fallback
    return min(high, max(low, float(value)))


def _point(value):
    if isinstance(value, (list, tuple)):
        value = [_number(x) for x in value]
    if (not isinstance(value, (list, tuple)) or len(value) != 3
            or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in value)):
        raise PlanError(f"a point must be three finite numbers [x, y, z], not {value!r}")
    return [min(1.0e5, max(-1.0e5, float(x))) for x in value]


# --- free space -------------------------------------------------------------------------------------------------------
def _into(solid, point):
    x, z = point[0] - solid["center"][0], point[2] - solid["center"][2]
    c, s = math.cos(math.radians(solid["yaw"])), math.sin(math.radians(solid["yaw"]))
    return x * c - z * s, point[1] - solid["center"][1], x * s + z * c


def inside(solid, point, grow=0.0):
    return all(abs(value) < half + grow for value, half in zip(_into(solid, point), solid["half"]))


def sees(solids, a, b, grow=0.05, thin=0.0):
    """The straight line from a to b meets no solid. One that contains b itself, or is a bar thinner than `thin`, is ignored."""
    for solid in solids:
        if sorted(solid["half"])[1] < thin or inside(solid, b, grow):
            continue
        start, end = _into(solid, a), _into(solid, b)
        low, high = 0.0, 1.0
        for p, q, half in zip(start, end, solid["half"]):
            half, d = half + grow, q - p
            if abs(d) < 1e-9:
                if abs(p) > half:
                    low, high = 1.0, 0.0
                continue
            first, second = sorted(((-half - p) / d, (half - p) / d))
            low, high = max(low, first), min(high, second)
        if low < high:
            return False
    return True


class Ground:
    """Occupancy grid of one actor for one height band, with a shortest path over it."""

    def __init__(self, solids, start, points, bottom, top, radius):
        blocking = [s for s in solids if s["center"][1] + s["half"][1] > bottom and s["center"][1] - s["half"][1] < top
                    and not self._over(s, start, radius)]
        xs, zs = [start[0]] + [p[0] for p in points], [start[2]] + [p[2] for p in points]
        span = max(max(xs) - min(xs), max(zs) - min(zs), 8 * radius)
        margin = span * 0.6 + 6 * radius
        self.x0, self.z0 = min(xs) - margin, min(zs) - margin
        width, depth = max(xs) + margin - self.x0, max(zs) + margin - self.z0
        self.cell = max(radius * 0.4, max(width, depth) / 220, 0.05)
        self.nx, self.nz = int(width / self.cell) + 2, int(depth / self.cell) + 2
        self.full = bytearray(self.nx * self.nz)
        for solid in blocking:
            reach = math.hypot(solid["half"][0], solid["half"][2]) + radius
            i0, i1 = (int((solid["center"][0] + sign * reach - self.x0) / self.cell) for sign in (-1, 1))
            k0, k1 = (int((solid["center"][2] + sign * reach - self.z0) / self.cell) for sign in (-1, 1))
            for k in range(max(0, k0), min(self.nz - 1, k1 + 1) + 1):
                for i in range(max(0, i0), min(self.nx - 1, i1 + 1) + 1):
                    if self._over(solid, self._place(i, k), radius):
                        self.full[k * self.nx + i] = 1

    @staticmethod
    def _over(solid, point, radius):
        x, _, z = _into(solid, point)
        dx, dz = max(abs(x) - solid["half"][0], 0.0), max(abs(z) - solid["half"][2], 0.0)
        return dx * dx + dz * dz < radius * radius

    def _place(self, i, k):
        return self.x0 + i * self.cell, 0.0, self.z0 + k * self.cell

    def _index(self, point):
        i = min(self.nx - 1, max(0, round((point[0] - self.x0) / self.cell)))
        return min(self.nz - 1, max(0, round((point[2] - self.z0) / self.cell))) * self.nx + i

    def free_near(self, point):
        """The point itself, or the nearest free place."""
        index = self._index(point)
        if not self.full[index]:
            return point
        i0, k0 = index % self.nx, index // self.nx
        for ring in range(1, max(self.nx, self.nz)):
            best = None
            for k in range(k0 - ring, k0 + ring + 1):
                for i in range(i0 - ring, i0 + ring + 1):
                    if max(abs(i - i0), abs(k - k0)) != ring or not (0 <= i < self.nx and 0 <= k < self.nz):
                        continue
                    if not self.full[k * self.nx + i]:
                        far = (i - i0) ** 2 + (k - k0) ** 2
                        if best is None or far < best[0]:
                            best = far, i, k
            if best:
                x, _, z = self._place(best[1], best[2])
                return [x, point[1], z]
        raise PlanError("there is no free space for the route")

    def open_line(self, a, b):
        steps = max(1, int(math.hypot(b[0] - a[0], b[2] - a[2]) / self.cell * 1.5))
        return not any(self.full[self._index((a[0] + (b[0] - a[0]) * n / steps, 0, a[2] + (b[2] - a[2]) * n / steps))]
                       for n in range(steps + 1))

    def path(self, a, b):
        """Corner points from a to b around the solids, without a itself."""
        if self.open_line(a, b):
            return [b]
        start, goal = self._index(a), self._index(b)
        nx, gx, gz = self.nx, goal % self.nx, goal // self.nx
        cost, came, queue = {start: 0.0}, {}, [(0.0, start)]
        while queue:
            _, here = heapq.heappop(queue)
            if here == goal:
                break
            i, k = here % nx, here // nx
            for di, dk in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                x, z = i + di, k + dk
                if not (0 <= x < nx and 0 <= z < self.nz):
                    continue
                there = z * nx + x
                if self.full[there] or (di and dk and (self.full[k * nx + x] or self.full[z * nx + i])):
                    continue
                value = cost[here] + (1.41421356 if di and dk else 1.0)
                if value < cost.get(there, 1e18):
                    cost[there], came[there] = value, here
                    heapq.heappush(queue, (value + math.hypot(x - gx, z - gz), there))
        else:
            raise PlanError(f"no way leads from [{a[0]:.1f}, {a[2]:.1f}] to [{b[0]:.1f}, {b[2]:.1f}]: solids close it off")
        cells = [goal]
        while cells[-1] != start:
            cells.append(came[cells[-1]])
        points = [[*self._place(c % nx, c // nx)] for c in reversed(cells)]
        points[0], points[-1] = list(a), list(b)
        out, at = [], 0
        while at < len(points) - 1:
            step = next(n for n in range(len(points) - 1, at, -1) if n == at + 1 or self.open_line(points[at], points[n]))
            out.append(points[step])
            at = step
        return out


class Air:
    """Shortest way of a flying body in three dimensions; climbing costs extra, so level flight wins."""

    def __init__(self, solids, start, goal, radius, floor):
        self.solids = [s for s in solids if self._gap(s, start) >= radius]
        self.radius, self.floor, self.start = radius, floor, start
        self.cell = max(radius * 0.8, math.dist(start, goal) / 40)
        self.known = {}

    @staticmethod
    def _gap(solid, point):
        return math.sqrt(sum(max(abs(value) - half, 0.0) ** 2 for value, half in zip(_into(solid, point), solid["half"])))

    def free(self, point):
        return point[1] >= self.floor and all(self._gap(s, point) >= self.radius for s in self.solids)

    def open_line(self, a, b):
        steps = max(1, int(math.dist(a, b) / self.radius * 2))
        return all(self.free([p + (q - p) * n / steps for p, q in zip(a, b)]) for n in range(1, steps + 1))

    def _place(self, key):
        return [value + self.cell * n for value, n in zip(self.start, key)]

    def _free_cell(self, key):
        if key not in self.known:
            self.known[key] = self.free(self._place(key))
        return self.known[key]

    def free_near(self, point):
        if self.free(point):
            return point
        for ring in range(1, 40):
            reach = ring * self.radius * 0.6
            spots = [[point[0] + reach * math.cos(turn * math.pi / 8) * math.cos(tilt), point[1] + reach * math.sin(tilt),
                      point[2] + reach * math.sin(turn * math.pi / 8) * math.cos(tilt)]
                     for tilt in (0.0, 0.6, -0.6, 1.2, -1.2) for turn in range(16)]
            for spot in spots:
                if self.free(spot):
                    return spot
        raise PlanError("there is no free space for the route")

    def path(self, goal, limit=60000):
        if self.open_line(self.start, goal):
            return [goal]
        first, last = (0, 0, 0), tuple(round((q - p) / self.cell) for p, q in zip(self.start, goal))
        moves = [(a, b, c, math.hypot(a, 1.6 * b, c)) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if a or b or c]
        cost, came, queue = {first: 0.0}, {}, [(0.0, first)]
        while queue and len(cost) < limit:
            _, here = heapq.heappop(queue)
            if max(abs(p - q) for p, q in zip(here, last)) <= 1:
                break
            for a, b, c, far in moves:
                there = here[0] + a, here[1] + b, here[2] + c
                value = cost[here] + far
                if value < cost.get(there, 1e18) and self._free_cell(there):
                    cost[there], came[there] = value, here
                    heapq.heappush(queue, (value + 1.2 * math.dist(there, last), there))
        else:
            raise PlanError("no way leads to [" + ", ".join(f"{x:.1f}" for x in goal) + "]: solids close it off")
        cells = [here]
        while cells[-1] != first:
            cells.append(came[cells[-1]])
        points = [self.start, *(self._place(c) for c in reversed(cells[:-1])), goal]
        out, at = [], 0
        while at < len(points) - 1:
            step = next(n for n in range(len(points) - 1, at, -1) if n == at + 1 or self.open_line(points[at], points[n]))
            out.append(points[step])
            at = step
        return out


# --- scenario to plan -------------------------------------------------------------------------------------------------
def _solids(take, gone):
    return [dict(solid, prop=index) for index, prop in enumerate(take["props"]) for solid in prop["solids"]
            if gone.get(prop["id"], NEVER) > 0.05]


def _walk_legs(solids, here, goal, low, high, radius):
    """Free path at one height band; the height changes evenly along it."""
    ground = Ground(solids, here, [goal], low, high, radius)
    goal = ground.free_near(goal)
    legs, done, before, out = ground.path(here, goal), 0.0, here, []
    total = sum(math.hypot(b[0] - a[0], b[2] - a[2]) for a, b in zip([here, *legs], legs)) or 1.0
    for leg in legs:
        done += math.hypot(leg[0] - before[0], leg[2] - before[2])
        before = leg
        out.append([leg[0], here[1] + (goal[1] - here[1]) * done / total, leg[2]])
    return out


def _fly_legs(solids, here, goal, half, radius, space):
    """Straight if it is clear, else around the buildings at the same height, else any way in three dimensions."""
    air = Air(solids, here, goal, radius, -1.0e9 if space else half[1] * 1.1)
    way = air.free_near(goal)
    if not space and not air.open_line(here, way):
        try:
            return _walk_legs(solids, here, way, min(here[1], way[1]) - half[1] * 1.1, max(here[1], way[1]) + half[1], radius)
        except PlanError:
            pass
    return air.path(way)


def _aim(solid, point, depth):
    """The point of a solid nearest to `point`, a little under its surface."""
    c, s = math.cos(math.radians(solid["yaw"])), math.sin(math.radians(solid["yaw"]))
    x, y, z = (max(-half + min(depth, half), min(half - min(depth, half), value)) for value, half in zip(_into(solid, point), solid["half"]))
    return [solid["center"][0] + x * c + z * s, solid["center"][1] + y, solid["center"][2] - x * s + z * c]


def _route(actor, item, solids, space, target=(), room=1.0):
    """The scenario's points joined by free paths, starting at the actor's own place, and then into a solid of `target`.
    `room` widens the berth."""
    half, start, fly = actor["half"], list(actor["center"]), item["moves"] == "fly"
    route = [start]
    goals = [_point(p) for p in item.get("route") or []]
    if target:
        goals = [p for p in goals if not any(inside(s, [p[0], p[1] if fly else start[1], p[2]]) for s in target)]
        near = goals[-1] if goals else start
        near = near if fly else [near[0], start[1], near[2]]
        goals.append(min((_aim(s, near, min(half)) for s in target), key=lambda p: math.dist(p, near)))
    for goal in goals:
        here = route[-1]
        if fly:
            goal = [goal[0], goal[1] if space else max(goal[1], half[1] * 1.2), goal[2]]
            route += _fly_legs(solids, here, goal, half, (half[1] + min(half[0], half[2])) / 2 * 1.35 * room, space)
        else:
            goal = [goal[0], start[1], goal[2]]
            low, high = start[1] - half[1] + min(0.35, half[1] * 0.5), start[1] + half[1]
            narrow = (min(half[0], half[2]) * 1.25 + 0.1) * room
            # SpatialDirector keeps a person this far from everything; closer places it does not accept.
            wide = max(narrow, math.hypot(half[0], half[2]) + 0.08) if actor["human"] else narrow
            try:
                route += _walk_legs(solids, here, goal, low, high, wide)
            except PlanError:
                if wide == narrow:
                    raise
                route += _walk_legs(solids, here, goal, low, high, narrow)
    if target:
        route.append(goal)   # the point inside the solid to be hit
    return [p for n, p in enumerate(route) if n == 0 or math.dist(p, route[n - 1]) > 0.02]


def _seated(actor):
    """The body box hangs above the level the person's eye line is counted from: a sitting pose."""
    base = actor["center"][1] - actor["half"][1]
    ground = actor.get("ground")
    if ground is None:
        ground = 0.0 if (actor.get("eye") or 0.0) > 2 * actor["half"][1] else base
    return base - ground > 0.15 and {"ground": ground}


def _turns(actor, rows, spots):
    """The turns the storyboard itself gives a person: [(time, point to face)]."""
    result = []
    for start, _, kind, details in rows:
        place = None
        if kind == "turn":
            angle = _number(details.get("angle_deg"))
            if isinstance(angle, (int, float)) and math.isfinite(angle):
                place = [actor["center"][0] + 1000 * math.sin(math.radians(angle)), 0.0, actor["center"][2] + 1000 * math.cos(math.radians(angle))]
        elif kind == "face_target":
            place = spots.get(details.get("target_id"))
        if place is not None:
            result.append((max(0.0, start), place))
    return result


def _on_feet(actor):
    """Somebody who sits in the Blocking Map and walks in the take stands up at full height."""
    seat = _seated(actor)
    if not seat:
        return actor
    # From the floor to the crown a sitting person measures about 0.77 of the standing height.
    half = (actor["center"][1] + actor["half"][1] - seat["ground"]) / 0.77 / 2
    return dict(actor, half=[actor["half"][0], half, actor["half"][2]], center=[actor["center"][0], seat["ground"] + half, actor["center"][2]])


def _carried(items, chosen):
    """What people have in their hands or pockets, unless the scenario sends it on a way of its own.
    Going with its holder is what such a thing does anyway, however the scenario puts it."""
    people = {item["id"] for item in items if item["human"]}
    result = {}
    for item in items:
        script, holder = chosen.get(item["id"]) or {}, item.get("held_by")
        own_way = script.get("moves", "still") != "still" and (
            script.get("route") or script.get("crash_into") or script.get("chases") not in (None, "", holder))
        if holder in people and not own_way:
            result[item["id"]] = holder
    return result


def _smashes(take, item, solids):
    """Slabs this actor goes through by breaking them: [(prop id, solids)], and every prop that is out of the way then."""
    result, through = [], set()
    for key in item.get("smashes") or []:
        mine = [s for s in solids if take["props"][s["prop"]]["id"] == key]
        if not mine:
            raise PlanError(f"{key!r} in smashes is not a solid of the scene")
        if any(breaking.frame(s) is None for s in mine):
            raise PlanError(f"{key} is too thick to break through; only walls, panels and doors up to {breaking.THICKEST_M:g} m. "
                            "Use crash_into for a massive thing")
        if key in [done for done, _ in result]:
            continue
        result.append((key, mine))
        through.add(mine[0]["prop"])
        ids = {prop["id"] for s in mine for prop in breaking.fixed_to(take["props"], s, key)}
        through |= {n for n, prop in enumerate(take["props"]) if prop["id"] in ids}
    return result, through


def _wall_gap(solid, point):
    """Distance from a point to the face of a slab, when the point is in front of it; else None."""
    u, _, n = breaking.local(breaking.frame(solid), point)
    return abs(n) - breaking.frame(solid)["hn"] if abs(u) <= breaking.frame(solid)["hu"] else None


def _check_smashes(actor, smashes, route, solids):
    for key, mine in smashes:
        if route and any(not sees(mine, a, b) for a, b in zip(route, route[1:])):
            continue
        gap = min((g for g in (_wall_gap(s, route[-1] if route else actor["center"]) for s in mine) if g is not None), default=9.0)
        if not route or gap > 1.3:
            raise PlanError(f"the route does not meet {key}, which must be broken; put one route point in front of it and one behind it")


def break_slabs(take, plan, motion):
    """Break what the actors run into. True when something broke; the motion itself does not change."""
    fps, index = take["fps"], {prop["id"]: n for n, prop in enumerate(take["props"])}
    for number, actor in enumerate(plan["actors"]):
        body, track = actor["actor"], motion["bodies"][number]
        tall, person = 2 * body["half"][1], body["human"]
        hand = 0.36 * tall if person else max(body["half"][0], body["half"][2])
        for order, (key, mine) in enumerate(actor["smashes"]):
            best = None
            for solid in mine:
                gaps = [_wall_gap(solid, row[:3]) for row in track]
                n = next((n for n, g in enumerate(gaps) if g is not None and g <= hand), None)
                if n is None:   # stops in front of it and strikes from there
                    n = next((n for n in range(2, len(track)) if gaps[n] is not None and gaps[n] < 1.3
                              and math.dist(track[n][:3], track[n - 1][:3]) * fps < 0.3 and n / fps > actor["start"] + 0.3), None)
                    n = None if n is None else min(n + round(0.6 * fps), len(track) - 1)
                if n is not None and (best is None or n < best[0]):
                    best = n, solid
            if best is None or key in plan["quiet"]:
                continue
            n, solid = best
            slab, place, when = breaking.frame(solid), track[n][:3], round(n / fps, 3)
            side = breaking.local(slab, place)[2]
            # The hole is where the body itself goes through, not where the blow started.
            crossing = next((row[:3] for row in track[n:] if breaking.local(slab, row[:3])[2] * side <= 0), None)
            if crossing is None:
                crossing = place
            u, w, _ = breaking.local(slab, crossing)
            if person:
                foot = w - body["half"][1]
                middle, radius = (u, foot + 0.56 * tall), (0.40 * tall, 0.62 * tall)
            else:
                middle, radius = (u, w), (body["half"][0] * 1.35 + 0.15, body["half"][1] * 1.5 + 0.15)
            way = [-math.copysign(1.0, side) * slab["n"][0], 0.0, -math.copysign(1.0, side) * slab["n"][2]]
            fast = math.dist(track[n][:3], track[max(0, n - 1)][:3]) * fps
            push = 4.2 + 0.7 * fast if person else 4.0 + 0.6 * fast
            prop = take["props"][index[key]]
            pieces, stay, boxes = breaking.shatter(solid, middle, radius, way, push, when, _tone(prop, index[key]), number * 31 + order)
            plan["pieces"] += pieces
            others = [s for s in plan["solids"] if s["prop"] not in actor["through"] or s["prop"] != index[key] and take["props"][s["prop"]]["kind"] == "wall"]
            plan["quiet"][key] = when
            plan["extra"].append({"name": prop["name"], "mesh": stay, "center": prop["center"], "half": prop["half"], "from": when,
                                  "tone": _tone(prop, index[key]), "solids": boxes + [s for s in mine if s is not solid]})
            for item in breaking.fixed_to(take["props"], solid, key):
                a, b, _ = breaking.local(slab, item["center"])
                if math.hypot((a - middle[0]) / radius[0], (b - middle[1]) / radius[1]) < 1.15 and item["id"] not in plan["quiet"]:
                    plan["pieces"].append(breaking.tear_off(item, slab, middle, radius, way, push, when, _tone(item, index[item["id"]]), index[item["id"]]))
                    plan["quiet"][item["id"]] = when
            for piece in plan["pieces"]:
                piece.setdefault("room", _room(piece, others))
            if person:
                arm = 1.0 if order % 2 == 0 else -1.0
                right = -way[2], 0.0, way[0]
                actor["blows"].append([when, [crossing[k] + right[k] * 0.06 * arm * tall for k in (0,)] + [place[1] + 0.31 * tall]
                                       + [crossing[2] + right[2] * 0.06 * arm * tall], arm])
                if crossing is place:
                    actor["face"] = (max(0.0, when - 0.6), _aim(solid, place, 0.0))
    return bool(plan["pieces"])


def _room(piece, solids):
    """How far a flying piece gets before a wall or furniture stops it."""
    speed = math.hypot(piece["v"][0], piece["v"][2])
    if speed < 0.01:
        return 0.0
    way, far = (piece["v"][0] / speed, piece["v"][2] / speed), speed * 1.6
    for height in (piece["center"][1], 0.15):
        start, reach = [piece["center"][0], height, piece["center"][2]], 0.0
        while reach < far and sees(solids, start, [start[0] + way[0] * (reach + 0.2), height, start[2] + way[1] * (reach + 0.2)], grow=0.06):
            reach += 0.2
        far = min(far, reach)
    return far


def _tone(prop, index):
    return 0.60 if prop["kind"] == "wall" else 0.62 + 0.035 * (index % 4)


def _toward(reach, stand, solids):
    """Where to turn while reaching: square to the wall or furniture that holds the thing, else to the thing itself."""
    if reach is None:
        return None
    when, place = reach
    holders = [s for s in solids if inside(s, place, 0.12) and not inside(s, stand)]
    if not holders:
        return reach
    largest = max(holders, key=lambda s: s["half"][0] * s["half"][1] * s["half"][2])
    return when, _aim(largest, stand, 0.0)


def _shoulder_reach(actor):
    return 0.7 * actor["half"][1] * 2


def build(take, scenario):
    """Checked plan of the take. Raises PlanError with a sentence the language model can act on."""
    if not isinstance(scenario, dict):
        raise PlanError("the scenario must be a JSON object")
    secs = take["duration_s"]
    actors = {item["id"]: item for item in take["actors"]}
    order = [item["id"] for item in take["actors"]]
    props = {item["id"] for item in take["props"]}
    gone, falls, linked, acts = {}, {}, [], []
    spots = {item["id"]: item["center"] for item in take["props"] + take["openings"] + take["actors"]}
    # Something that is crashed into bursts when it is hit, not before.
    hits = {item.get("crash_into"): item.get("id") for item in scenario.get("actors") or [] if isinstance(item, dict) and item.get("crash_into")}
    for event in scenario.get("events") or []:
        target, kind = event.get("target"), event.get("type")
        if kind == "fall" and not target:
            target = event.get("actor")   # the one who falls is named in either field
        when, cause = _finite(event.get("time_s"), secs / 2, 0.0, secs), event.get("after_crash_of") or hits.get(target)
        if cause in actors:
            when = NEVER
            if kind not in ("face", "reach"):
                linked.append((kind, target, cause))
        if kind in ("face", "reach"):
            who = event.get("actor")
            if who not in actors or not actors[who]["human"] or target not in spots or target == who:
                raise PlanError(f"{kind} needs a person in actor and another thing in target, not {who!r} and {target!r}")
            acts.append((who, kind, 0.0 if when == NEVER else when, spots[target], target))
        elif kind == "fall" and target in actors and actors[target]["human"]:
            falls[target] = when
        elif kind == "explode" and (target in actors or target in props):
            gone[target] = when
        else:
            raise PlanError(f"event {kind!r} cannot happen to {target!r}")
    solids = _solids(take, gone)
    chosen = {}
    for item in scenario.get("actors") or []:
        key = item.get("id") if isinstance(item, dict) else None
        if key not in actors:
            raise PlanError(f"actor {key!r} is not in the scene; use one of {order}")
        chosen.setdefault(key, item)
    carried = _carried(take["actors"], chosen)
    plan = {"quiet": {}, "extra": [], "pieces": [], "actors": [], "gone": gone, "linked": linked, "solids": solids, "shots": []}
    for key in order:
        actor, item = actors[key], dict(chosen.get(key) or {"moves": "still"})
        moves = item.get("moves") if item.get("moves") in MOVES else "still"
        if actor["human"] and moves in ("fly", "drive"):
            moves = "walk"
        if not actor["human"] and moves == "walk":
            moves = "drive"
        if key in carried:
            moves = "still"
        if moves == "walk" or key in falls or actor.get("posture") == "standing":
            risen, actor = bool(_seated(actor)) if actor["human"] else False, _on_feet(actor) if actor["human"] else actor
        else:
            risen = False
        item["moves"] = moves
        crash = item.get("crash_into") or None
        if crash == key or (crash and crash not in actors and crash not in props):
            raise PlanError(f"actor {key} cannot crash into {crash!r}")
        if moves == "still":
            crash = None
        hit = [s for s in solids if take["props"][s["prop"]]["id"] == crash]
        if crash in props and not hit:
            raise PlanError(f"actor {key} cannot crash into {crash}: it has no solid body")
        chase = item.get("chases") if item.get("chases") in actors and item.get("chases") != key else None
        # A wall is hit from the actor's own route; another actor is hit by chasing it.
        chase = None if hit else crash if crash in actors else chase
        body = "person" if actor["human"] else item.get("body") if item.get("body") in ("ship", "car", "block") else "block"
        try:
            smashes, through = _smashes(take, item, solids) if moves != "still" else ([], set())
            clear = [s for s in solids if s["prop"] not in through]
            route = [] if moves == "still" or chase else _route(actor, item, clear, take["space"], hit)
            _check_smashes(actor, smashes, route, solids)
        except PlanError as error:
            raise PlanError(f"actor {key}: {error}") from error
        if moves != "still" and not chase and len(route) < 2:
            moves = "still"
        # What is smashed needs no gesture of its own: the blow is one.
        gestures = {kind: (when, place) for who, kind, when, place, what in acts if who == key and what not in (item.get("smashes") or [])}
        turns = _turns(actor, take["authored"].get(key, []), spots) if actor["human"] else []
        if turns:
            gestures.pop("face", None)   # the storyboard says when this person turns and where to
        if actor["human"] and moves == "still" and (gestures or turns or risen) and not _seated(actor):
            moves, item["speed_mps"], item["start_s"] = "walk", 0.0, 0.0   # on their feet, in place
        limits = {"walk": (0.0, 8.0, 1.4), "drive": (0.5, 70.0, 12.0), "fly": (1.0, 400.0, 45.0), "still": (0, 0, 0)}[moves]
        speed = _finite(item.get("speed_mps"), limits[2], limits[0], limits[1])
        length = 2 * max(actor["half"][0], actor["half"][2])
        if hit:   # fast enough to get there with time left to see it, within reason
            way = sum(math.dist(a, b) for a, b in zip(route, route[1:]))
            left = max(0.3, 0.75 * (secs - _finite(item.get("start_s"), 0.0, 0.0, secs)))
            speed = min(limits[1], max(speed, min(way / left, speed * 1.8)))
        radius = max(TURN_LENGTHS.get(item.get("turning"), 3.8) * length, 2.0)
        thrust = max(4.0, 2.2 * speed) if moves == "walk" else max(speed * speed / radius, 3.0, speed * 0.6)
        # A mannequin that never leaves its pose keeps the exact figure of the Blocking Map: sitting, lying, leaning.
        own = moves != "still" or key in falls
        plan["actors"].append({
            "id": key, "moves": MOVES[moves], "body": BODIES[body] if own else 4, "speed": speed, "thrust": thrust, "ahead": 0.42, "room": 1.0, "item": item,
            "start": _finite(item.get("start_s"), 0.0, 0.0, secs), "rolling": bool(item.get("already_moving")) and moves != "still",
            "smashes": smashes, "open": clear, "blows": [], "crash": crash, "hit": hit, "onward": item.get("ending") == "continue",
            "through": sorted(through), "chase": order.index(chase) if chase else -1,
            "fall": falls.get(key, NEVER), "gone": gone.get(key, NEVER), "route": route, "actor": actor,
            "carrier": order.index(carried[key]) if key in carried else -1,
            "turns": turns, "face": gestures.get("face") or _toward(gestures.get("reach"), route[-1] if route else actor["center"], solids)
                    or (NEVER, [0.0, 0.0, 0.0]),
            "reach": gestures.get("reach") or (NEVER, [0.0, 0.0, 0.0])})
    plan["shots"] = _shots(take, scenario, plan, actors, order)
    return plan


def steer_clear(take, plan, index):
    """After an unwanted contact: a wider berth, a shorter look ahead, stronger turning, a little less speed."""
    actor = plan["actors"][index]
    actor["thrust"] *= 1.45
    actor["ahead"] *= 0.75
    actor["speed"] *= 0.95
    if actor["route"]:
        try:
            actor["route"] = _route(actor["actor"], actor["item"], actor["open"], take["space"], actor["hit"], actor["room"] + 0.2)
            actor["room"] += 0.2
        except PlanError:
            pass   # the passage is too narrow for more room


def link_events(plan, motion, fps=24):
    """Start what depends on the motion: events caused by a crash, and gestures once the person has arrived.
    True when something changed."""
    changed = False
    for actor, track in zip(plan["actors"], motion["bodies"]):
        for name in ("face", "reach"):
            when, place = actor[name]
            if when >= NEVER or not actor["route"]:
                continue
            speeds = [math.dist(a[:3], b[:3]) * fps for a, b in zip(track, track[1:])]
            there = [n for n in range(1, len(speeds)) if n / fps >= when and speeds[n] < 0.3 and n / fps > actor["start"] + 0.3
                     and (name == "face" or math.dist(track[n][:3:2], place[::2]) < _shoulder_reach(actor["actor"]))]
            if there and there[0] / fps > when + 0.05:
                actor[name], changed = (there[0] / fps, place), True
    for kind, target, cause in plan["linked"]:
        times = [h["time"] for h in motion["hits"] if h["wrecked"] and plan["actors"][h["actor"]]["id"] == cause]
        if not times:
            continue
        when = round(times[0] + 0.05, 3)
        actor = next((a for a in plan["actors"] if a["id"] == target), None)
        if kind == "fall":
            changed, actor["fall"] = changed or actor["fall"] != when, when
        else:
            changed, plan["gone"][target] = changed or plan["gone"][target] != when, when
            if actor:
                actor["gone"] = when
    return changed


def _height(shot, view, actor, dist, space):
    """Camera height over the point the engine measures from: the chest of a person, the centre of anything else."""
    if view == "fixed":
        return 0.0
    body, half = actor["actor"], actor["actor"]["half"][1]
    flies = space or actor["moves"] == MOVES["fly"] or not body["human"] and body["center"][1] - half > 2.0
    if flies:
        return _finite(shot.get("height_m"), 0.0, -half * 0.8 if not space else -dist, dist * 1.5)
    origin = half * (1.72 if view == "shoulder" else 1.45 if body["human"] else 1.0)   # above the floor under the body
    return _finite(shot.get("height_m"), origin, 0.25, origin + dist * 1.5) - origin


def _shots(take, scenario, plan, actors, order):
    raw, secs = [s for s in scenario.get("shots") or [] if isinstance(s, dict)], take["duration_s"]
    if not raw:
        raise PlanError("at least one shot is required")
    if take["shots"]:
        times = [(s["shot_id"], s["start_s"], s["end_s"]) for s in take["shots"]]
        if len(raw) != len(times):
            raise PlanError(f"{len(times)} shots are required, not {len(raw)}")
    else:
        cuts = sorted({round(_finite(c, 0, 0, secs), 3) for c in scenario.get("cuts") or []} - {0.0})
        cuts = cuts[:len(raw) - 1]
        if len(cuts) != len(raw) - 1 or any(b - a < 0.4 for a, b in zip([0.0, *cuts], [*cuts, secs])):
            cuts = [secs * n / len(raw) for n in range(1, len(raw))]
        edges = [0.0, *cuts, secs]
        times = [(f"shot_{n + 1:02d}", edges[n], edges[n + 1]) for n in range(len(raw))]
    shots = []
    for shot, (name, start, end) in zip(raw, times):
        subject = shot.get("subject")
        if subject not in actors:
            raise PlanError(f"shot subject {subject!r} is not an actor; use one of {order}")
        look = shot.get("look_at") if shot.get("look_at") in actors and shot.get("look_at") != subject else None
        view = shot.get("view") if shot.get("view") in (*ANGLES, "fixed", "shoulder") else "follow"
        if view == "shoulder" and look is None:
            view = "follow"
        half = actors[subject]["half"]
        size = 2 * max(half)
        near, far, usual = (1.2, 25.0, 3.0) if actors[subject]["human"] else (size * 1.1, size * 14, size * 3)
        if view == "shoulder":
            near, far, usual = 0.5, 2.5, 0.9
        dist = _finite(shot.get("distance_m"), usual, near, far)
        spot = _point(shot["position"]) if view == "fixed" else [0.0, 0.0, 0.0]
        shots.append({
            "id": name, "start": start, "end": end, "view": {"fixed": 1, "shoulder": 2}.get(view, 0), "name": view,
            "subject": order.index(subject), "look": order.index(look or subject), "angle": ANGLES.get(view, 180.0),
            "orbit": _finite(shot.get("orbit_deg_per_s"), 25.0, -90.0, 90.0) if view == "orbit" else 0.0,
            "dist": dist, "height": _height(shot, view, plan["actors"][order.index(subject)], dist, take["space"]),
            "fov": _finite(shot.get("fov_deg"), 50.0, 18.0, 90.0), "spot": spot, "keys": [], "aim": False,
            "storyboard": shot.get("storyboard_camera") is not False})
    return shots


# --- text for the engine ----------------------------------------------------------------------------------------------
def _join(*values):
    out = []
    for value in values:
        if isinstance(value, (list, tuple)):
            out.append(_join(*value))
        elif isinstance(value, bool):
            out.append("1" if value else "0")
        else:
            out.append(f"{value:.6g}" if isinstance(value, float) else str(value))
    return " ".join(filter(None, out))


def _mesh(mesh):
    return _join(len(mesh["v"]), len(mesh["t"])) + "\n" + "\n".join(_join(p) for p in mesh["v"]) + "\n" + "\n".join(
        _join(t) for t in mesh["t"])


def _ledges(prop):
    """Floor lines on tall plain boxes; without them speed cannot be read off a blank wall."""
    points, triangles = [], []
    for solid in prop["solids"]:
        hx, hy, hz = solid["half"]
        if solid["shape"] != "box" or hy < 6 or min(hx, hz) < 2:
            continue
        c, s = math.cos(math.radians(solid["yaw"])), math.sin(math.radians(solid["yaw"]))
        step, level = max(4.0, 2 * hy / 40), 4.0
        while level < 2 * hy - 1:
            first = len(points)
            for y in (level, level + 0.6):
                for x, z in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    x, z = x * (hx + 0.25), z * (hz + 0.25)
                    points.append([solid["center"][0] + x * c + z * s, solid["center"][1] - hy + y, solid["center"][2] - x * s + z * c])
            for a, b, d, e in ((0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0), (4, 7, 6, 5), (0, 1, 2, 3)):
                triangles += [[first + a, first + b, first + d], [first + a, first + d, first + e]]
            level += step
    return points, triangles


def _faces(actor):
    rows = sorted([row for row in (*actor["turns"], actor["face"]) if row[0] < NEVER], key=lambda row: row[0])
    return [len(rows), *(x for when, place in rows for x in (when, *place))]


def take_text(take, plan):
    """The complete input of `action_previs`."""
    space = take["space"]
    out = [_join(take["duration_s"], take["fps"], take["width"], take["height"], 0.0 if space else 9.81, not space), str(len(take["props"]) + len(plan["extra"]))]
    for index, prop in enumerate(take["props"]):
        points, triangles = _ledges(prop)
        first = len(prop["mesh"]["v"])
        mesh = {"v": prop["mesh"]["v"] + points, "t": prop["mesh"]["t"] + [[n + first for n in t] for t in triangles]}
        loud, quiet = plan["gone"].get(prop["id"], NEVER), plan["quiet"].get(prop["id"], NEVER)
        out.append(_join(_tone(prop, index), 0.0, min(loud, quiet), loud < quiet, prop["center"], prop["half"]) + "\n" + _mesh(mesh))
    for prop in plan["extra"]:
        out.append(_join(prop["tone"], prop["from"], NEVER, False, prop["center"], prop["half"]) + "\n" + _mesh(prop["mesh"]))
    out.append(str(len(plan["pieces"])))
    out += [_join(p["tone"], p["center"], p["v"], p["axis"], p["turn"], p["rest"], p["room"], p["from"], p["free"]) + "\n" + _mesh(p["mesh"])
            for p in plan["pieces"]]
    solids = plan["solids"] + [dict(s, prop=len(take["props"]) + n) for n, prop in enumerate(plan["extra"]) for s in prop["solids"]]
    out.append(str(len(solids)))
    out += [_join(s["prop"], s["center"], s["half"], s["yaw"]) for s in solids]
    places = [p["id"] for p in take["props"]] + [None] * len(plan["extra"]) + [a["id"] for a in plan["actors"]]
    out.append(str(len(plan["actors"])))
    for a in plan["actors"]:
        b = a["actor"]
        out.append(_join(a["moves"], a["body"], b["center"], b["half"], b["right"], b["up"], b["forward"], a["speed"], a["thrust"], a["ahead"],
                         a["start"], a["rolling"], -1 if a["crash"] is None else places.index(a["crash"]), a["onward"], a["chase"], a["fall"], a["gone"], a["carrier"], _faces(a), a["reach"], len(a["route"])))
        out += [_join(p) for p in a["route"]]
        out += [_join(len(a["through"]), a["through"]), _join(len(a["blows"])), *(_join(b) for b in a["blows"])]
        if a["body"] == 4:
            out.append(_mesh(b["mesh"]))
    out.append(str(len(plan["shots"])))
    out += [_join(s["start"], s["end"], s["view"], s["subject"], s["look"], s["aim"], s["angle"], s["orbit"], s["dist"], s["height"],
                  s["fov"], s["spot"], s["spot"], s["spot"], len(s["keys"]), [x for key in s["keys"] for x in key]) for s in plan["shots"]]
    out.append(str(END))
    return "\n".join(out) + "\n"


# --- what came back ---------------------------------------------------------------------------------------------------
def read_motion(text, count):
    lenses, bodies, hits = [], [[] for _ in range(count)], []
    for line in text.splitlines():
        kind, *rest = line.split()
        if kind == "C":
            lenses.append([float(x) for x in rest[1:]])
        elif kind == "A":
            bodies[int(rest[1])].append([float(x) for x in rest[2:]])
        elif kind == "X":
            hits.append({"actor": int(rest[0]), "time": float(rest[1]), "prop": int(rest[2]), "wrecked": rest[3] == "true"})
    return {"lenses": lenses, "bodies": bodies, "hits": hits}


def _visible(solids, eyes, marks, thin):
    return sum(sees(solids, eye, mark, thin=thin) for eye, mark in zip(eyes, marks)) / len(marks)


def _place_fixed(shot, solids, marks, size, space, thin):
    base, reach = shot["spot"], max(3.0, min(math.dist(shot["spot"], m) for m in marks))
    floor = -1.0e9 if space else 0.3

    def score(eye):
        if eye[1] < floor or any(inside(s, eye, max(0.35, 0.04 * reach)) for s in solids):
            return -1.0
        return _visible(solids, [eye] * len(marks), marks, thin)

    best, best_score = base, score(base)
    if best_score < 0.65:
        for ring in (0.15, 0.3, 0.5, 0.8, 1.2):
            for step in range(12):
                angle = step * math.pi / 6
                for lift in (0.0, 0.25, -0.2):
                    eye = [base[0] + math.cos(angle) * ring * reach, max(floor, base[1] + lift * reach), base[2] + math.sin(angle) * ring * reach]
                    value = score(eye) - 0.12 * ring
                    if value > best_score + 0.05:
                        best, best_score = eye, value
        shot["spot"] = [round(x, 3) for x in best]
    # A standing camera may be far away; a longer lens keeps the subject readable at its nearest point.
    near = max(min(math.dist(best, m) for m in marks), 0.1)
    shot["fov"] = max(18.0, min(shot["fov"], math.degrees(2 * math.atan(size / (0.24 * near)))))


def _covered(eye, mark, others):
    """Another actor sits at the camera or right in front of it."""
    way = [q - p for p, q in zip(eye, mark)]
    length = sum(x * x for x in way) or 1.0
    for place, size in others:
        t = max(0.0, min(0.7, sum((p - e) * w for p, e, w in zip(place, eye, way)) / length))
        if math.dist(place, [e + w * t for e, w in zip(eye, way)]) < size * (1.8 - 1.4 * t):   # nearer means larger
            return True
    return False


def _place_moving(shot, solids, rows, marks, others, thin):
    """The nearest to the wanted place from which the subject is hidden neither by solids nor by another actor."""
    def score(turn, lift, zoom):
        clear, turn = 0, math.radians(shot["angle"] + turn)
        dist, height = shot["dist"] * zoom, shot["height"] + lift * shot["dist"]
        for row, mark, bodies in zip(rows, marks, others):
            length = math.hypot(row[3], row[5]) or 1.0
            f = row[3] / length, row[5] / length
            eye = [mark[0] + (f[0] * math.cos(turn) - f[1] * math.sin(turn)) * dist, mark[1] + height,
                   mark[2] + (f[1] * math.cos(turn) + f[0] * math.sin(turn)) * dist]
            clear += sees(solids, eye, mark, thin=thin) and not _covered(eye, mark, bodies)
        return clear / len(marks)

    if score(0, 0.0, 1.0) >= 0.85:
        return
    price = {180: 0.05} if shot["name"] == "side" else {}   # one side is as good as the other
    options = [(score(turn, lift, zoom) - price.get(turn, abs(turn) / 400) - lift * 1.5 - abs(math.log(zoom)) / 3, turn, lift, zoom)
               for turn in (0, 25, -25, 50, -50, 180, 80, -80) for lift in (0.0, 0.2, 0.35) for zoom in (1.0, 0.65, 1.5, 2.0)]
    _, turn, lift, zoom = max(options)
    shot["angle"] += turn
    shot["height"] += lift * shot["dist"]
    shot["dist"] *= zoom


VIEW_ANGLES = {"frontal": 0.0, "three_quarter": 45.0, "profile": 90.0, "back": 180.0}
FRAMINGS = {"medium": 46.0, "medium_closeup": 38.0, "closeup": 30.0}


def _metric_keys(raw):
    keys = [[float(key["time_s"]), *_point(key["position_m"]), *_point(key["look_at_m"]), _finite(key.get("fov_y_deg"), 50.0, 5.0, 120.0)]
            for key in raw.get("keyframes") or []]
    return sorted(keys)


def _relative_keys(raw, shot, take, plan, motion):
    """A camera tied to a subject, as SpatialDirector defines it: it travels with the subject, and the direction is the one
    the subject faced when the shot began."""
    subject = raw["subject"]
    index = next(n for n, actor in enumerate(plan["actors"]) if actor["id"] == subject["char_id"])
    body, track, fps = plan["actors"][index]["actor"], motion["bodies"][index], take["fps"]
    rise = body["half"][1] * 0.86 if body["human"] else 0.0   # the eye line over the centre
    authored = sorted([float(key["time_s"]), _finite(key.get("distance_m"), 3.0, 0.2, 1.0e4), _finite(key.get("vertical_angle_deg"), 0.0, -89.0, 89.0),
                       _finite(key.get("fov_y_deg"), 50.0, 5.0, 120.0)] for key in raw["keyframes"])
    first = track[min(len(track) - 1, round(shot["start"] * fps))]
    length = math.hypot(first[3], first[5]) or 1.0
    f, turn = (first[3] / length, first[5] / length), math.radians(VIEW_ANGLES[subject["view"]] * (-1 if subject.get("side") == "left" else 1))
    way, keys = (f[0] * math.cos(turn) - f[1] * math.sin(turn), f[1] * math.cos(turn) + f[0] * math.sin(turn)), []
    for n in range(round(shot["start"] * fps), min(len(track), math.ceil(shot["end"] * fps) + 1), 2):
        t = n / fps
        after = next((key for key in authored if key[0] >= t), authored[-1])
        before = next((key for key in reversed(authored) if key[0] <= t), authored[0])
        x = 0.0 if after[0] <= before[0] else (t - before[0]) / (after[0] - before[0])
        dist, angle, fov = (a + (b - a) * x for a, b in zip(before[1:], after[1:]))
        eye = [track[n][0], track[n][1] + rise, track[n][2]]
        run = dist * math.cos(math.radians(angle))
        keys.append([t, eye[0] + way[0] * run, eye[1] + dist * math.sin(math.radians(angle)), eye[2] + way[1] * run, *eye, fov])
    return keys


def _on_keys(keys, t):
    after = next((n for n, key in enumerate(keys) if key[0] >= t), len(keys) - 1)
    a, b = keys[max(0, after - 1)], keys[after]
    x = 1.0 if b[0] <= a[0] else max(0.0, min(1.0, (t - a[0]) / (b[0] - a[0])))
    return [p + (q - p) * x for p, q in zip(a[1:], b[1:])]


def _judge(keys, shot, take, plan, motion, solids):
    """How well a given camera serves the action that really happens:
    (share of time with a clear sight of the subject, share with the subject in frame, its mean share of the frame height)."""
    fps, body = take["fps"], plan["actors"][shot["subject"]]["actor"]
    track, thin, aspect = motion["bodies"][shot["subject"]], 0.5 * body["half"][0], take["width"] / take["height"]
    clear = framed = size = 0
    moments = [shot["start"] + (shot["end"] - shot["start"]) * (n + 0.5) / 12 for n in range(12)]
    for t in moments:
        mark = track[min(len(track) - 1, round(t * fps))][:3]
        # A close view of a face shows the person as well as a full figure does.
        parts = [[mark[0], mark[1] + rise * body["half"][1], mark[2]] for rise in ((0.84, 0.45, 0.0) if body["human"] else (0.0,))]
        x, y, z, *look, fov = _on_keys(keys, t)
        eye, far = [x, y, z], math.dist([x, y, z], mark) or 0.01
        clear += not any(inside(s, eye, 0.05) for s in solids) and any(sees(solids, eye, part, thin=thin) for part in parts)
        tall = math.tan(math.radians(fov) / 2)
        size += max(body["half"]) / (far * tall)
        ahead = [b - a for a, b in zip(eye, look)]
        length = math.sqrt(sum(v * v for v in ahead)) or 1.0
        ahead = [v / length for v in ahead]
        flat = math.hypot(ahead[0], ahead[2]) or 1e-6
        right = (-ahead[2] / flat, 0.0, ahead[0] / flat)
        up = (right[1] * ahead[2] - right[2] * ahead[1], right[2] * ahead[0] - right[0] * ahead[2], right[0] * ahead[1] - right[1] * ahead[0])
        shown = False
        for part in parts:
            to = [b - a for a, b in zip(eye, part)]
            depth, across, above = (sum(p * q for p, q in zip(to, axis)) for axis in (ahead, right, up))
            shown = shown or depth > 0 and abs(above) < 0.8 * depth * tall and abs(across) < 0.75 * depth * tall * aspect
        framed += shown
    return clear / 12, framed / 12, size / 12


def follow_storyboard(take, plan, motion):
    """Run the storyboard's own camera wherever it serves the action; returns notes about the shots where it does not."""
    notes = []
    # The camera may look and go through what the action breaks.
    solids = [s for s in plan["solids"] if take["props"][s["prop"]]["id"] not in plan["quiet"] and take["props"][s["prop"]]["id"] not in plan["gone"]]
    for number, (shot, asked) in enumerate(zip(plan["shots"], take["shots"])):
        raw = asked["raw"]
        if not shot["storyboard"]:
            continue
        mode = raw.get("mode") or "metric"
        ids = [actor["id"] for actor in plan["actors"]]
        try:
            if mode == "ots":
                shot.update(view=2, name="shoulder", subject=ids.index(raw["foreground_id"]), look=ids.index(raw["target_id"]),
                            angle=-1.0 if raw.get("side") == "left" else 1.0, dist=0.9, height=0.0, fov=FRAMINGS[raw.get("framing") or "medium_closeup"])
                continue
            if mode == "subject_relative":
                shot["subject"] = shot["look"] = ids.index(raw["subject"]["char_id"])
                keys = _relative_keys(raw, shot, take, plan, motion)
            else:
                keys = _metric_keys(raw)
            if not keys:
                raise ValueError("no keyframes")
        except (KeyError, ValueError, TypeError, StopIteration, AttributeError):
            notes.append(f"план {number + 1}: камера раскадровщика не читается, взята запасная")
            continue
        clear, framed, size = _judge(keys, shot, take, plan, motion, solids)
        if framed < 0.7 and not plan["actors"][shot["subject"]]["route"]:
            # Nobody has to be followed here, so the storyboard may well look at somebody else.
            others = [(_judge(keys, {**shot, "subject": n}, take, plan, motion, solids), n) for n, a in enumerate(plan["actors"]) if a["carrier"] < 0]
            best, n = max(others, key=lambda pair: (pair[0][1], pair[0][0]))
            if best[1] >= 0.7:
                (clear, framed, size), shot["subject"] = best, n
        if clear < 0.5 or (framed < 0.7 and size < 0.05) or size < 0.02:
            notes.append(f"план {number + 1}: камера раскадровщика теряет героя, взята запасная")
            continue
        shot.update(view=3, name="storyboard", keys=keys, aim=framed >= 0.7)
    return notes


def place_cameras(take, plan, motion):
    """Correct cameras that stand in a solid or cannot see their subject. True when something changed."""
    before = [dict(shot) for shot in plan["shots"]]
    for shot in plan["shots"]:
        first, last = round(shot["start"] * take["fps"]), max(round(shot["end"] * take["fps"]) - 1, 0)
        track = motion["bodies"][shot["subject"]]
        times = [min(len(track) - 1, first + (last - first) * n // 8) for n in range(9)]
        rows = [track[n] for n in times]
        others = [[(body[n][:3], max(actor["actor"]["half"])) for body, actor in zip(motion["bodies"], plan["actors"])
                   if body is not track and actor["carrier"] != shot["subject"]] for n in times]
        thin = 0.5 * plan["actors"][shot["subject"]]["actor"]["half"][0]
        marks, size = [row[:3] for row in rows], 2 * max(plan["actors"][shot["subject"]]["actor"]["half"])
        if shot["view"] == 1:
            _place_fixed(shot, plan["solids"], marks, size, take["space"], thin)
        elif shot["view"] == 0 and shot["name"] != "orbit":
            # The camera goes with its subject through what the subject breaks.
            whole = [s for s in plan["solids"] if take["props"][s["prop"]]["id"] not in plan["quiet"]]
            _place_moving(shot, whole, rows, marks, others, thin)
    return plan["shots"] != before


def _thin(rows, tolerance, limit=20):
    """Keyframes whose straight-line interpolation stays within the tolerance of every row (time first)."""
    keep, spans = {0, len(rows) - 1}, [(0, len(rows) - 1)]
    while spans and len(keep) < limit:
        worst = None
        for a, b in spans:
            for n in range(a + 1, b):
                f = (rows[n][0] - rows[a][0]) / (rows[b][0] - rows[a][0])
                error = max(abs(rows[a][k] + f * (rows[b][k] - rows[a][k]) - rows[n][k]) / tolerance[k - 1] for k in range(1, len(rows[n])))
                if error > 1 and (worst is None or error > worst[0]):
                    worst = error, n, (a, b)
        if worst is None:
            break
        _, n, span = worst
        keep.add(n)
        spans.remove(span)
        spans += [(span[0], n), (n, span[1])]
    return [rows[n] for n in sorted(keep)]


def _angles(forward, up):
    """Yaw, pitch and roll as SpatialDirector's rigid tracks define them."""
    yaw, pitch = math.atan2(forward[0], forward[2]), math.asin(max(-1.0, min(1.0, forward[1])))
    level = (math.cos(yaw), 0.0, -math.sin(yaw))
    above = (-math.sin(yaw) * math.sin(pitch), math.cos(pitch), -math.cos(yaw) * math.sin(pitch))
    roll = math.atan2(-sum(a * b for a, b in zip(up, level)), sum(a * b for a, b in zip(up, above)))
    return [math.degrees(x) for x in (yaw, pitch, roll)]


def camera_document(take, plan, motion):
    """The rendered cameras and motion as a [CAMERA JSON] body."""
    fps, secs = take["fps"], take["duration_s"]
    document = {"shots": [], "object_tracks": [], "character_actions": []}
    for shot in plan["shots"]:
        rows = [[n / fps, *lens[:7]] for n, lens in enumerate(motion["lenses"]) if shot["start"] - 1e-6 <= n / fps < shot["end"] - 1e-6]
        size = max(0.05, 0.01 * math.dist(rows[0][1:4], rows[0][4:7]))
        keys = _thin(rows, [size] * 6 + [1.0], 10)
        document["shots"].append({"shot_id": shot["id"], "start_s": shot["start"], "end_s": shot["end"], "mode": "metric", "keyframes": [
            {"time_s": shot["start"] if n == 0 else round(row[0], 4), "position_m": [round(x, 3) for x in row[1:4]],
             "look_at_m": [round(x, 3) for x in row[4:7]], "fov_y_deg": round(row[7], 2)} for n, row in enumerate(keys)]})
    for index, item in enumerate(plan["actors"]):
        track, actor = motion["bodies"][index], item["actor"]
        # SpatialDirector is told what somebody has on them by the storyboard, not by a track of its own.
        if item["carrier"] >= 0 or max(math.dist(row[:3], track[0][:3]) for row in track) < 0.05:
            continue
        if not actor["human"]:
            rows, last = [], [actor["yaw"], actor["pitch"], actor["roll"]]
            for n, row in enumerate(track):
                now = last if n == 0 else [a + (b - a + 180) % 360 - 180 for a, b in zip(last, _angles(row[3:6], row[6:9]))]
                rows.append([n / fps, *(actor["center"] if n == 0 else row[:3]), *now])
                last = now
            size = max(0.05, 0.12 * max(actor["half"]))
            document["object_tracks"].append({"char_id": item["id"], "keyframes": [
                {"time_s": round(r[0], 4), "center_m": [round(x, 4) for x in r[1:4]], "yaw_deg": round(r[4], 2),
                 "pitch_deg": round(r[5], 2), "roll_deg": round(r[6], 2)} for r in _thin(rows, [size] * 3 + [5.0] * 3, 16)]})
        else:
            # SpatialDirector finds the way itself, so one walk is one command from the first step to the last.
            moving = [n for n in range(1, len(track)) if math.dist(track[n][:3], track[n - 1][:3]) * fps > 0.1]
            document["character_actions"].append({
                "char_id": item["id"], "action": "move_to", "start_s": round((moving[0] - 1) / fps, 3),
                "end_s": round(min(moving[-1] / fps, secs), 3), "position_m": [round(track[moving[-1]][k], 3) for k in (0, 2)]})
    return {key: value for key, value in document.items() if value}
