"""The camera of a previs: a shot is asked for in the words of a film set, and this file finds where the camera stands.

The way Bloodshot's own guide frames a shot (skills/bloodshot/references/camera.md): say what fills the frame, keep one
fixed lens, derive the place of the camera from that once for the whole shot, and move only along one plain line.
Nobody, neither a language model nor a storyboard, hands over coordinates, look-at points and zooms separately.
"""

import math

# What fills the height of the frame: (centre from the floor, height), in heights of a person / in lengths of a thing.
PERSON = {"extreme_wide": (0.5, 5.5), "wide": (0.5, 2.5), "full": (0.5, 1.28), "medium": (0.755, 0.64), "close": (0.89, 0.4)}
THING = {"extreme_wide": 8.0, "wide": 4.5, "full": 2.1, "medium": 1.35, "close": 0.8}
SIZES = (*PERSON, "detail")
ANGLES = {"front": 0.0, "three_quarter": 40.0, "side": 90.0, "three_quarter_back": 140.0, "back": 180.0, "over_shoulder": 180.0}
HEIGHTS = ("low", "eye", "high")
MOVES = ("still", "push_in", "pull_back", "follow", "arc", "orbit", "rise")
# Vertical fields of view of 35, 44 and 50 mm on a 24 mm high frame; wider ones are only for rooms too small for these.
LENS = {"extreme_wide": 38.0, "wide": 38.0, "full": 31.0, "medium": 31.0, "close": 27.0, "detail": 27.0}
TRIES = 500   # places tried for one shot, the nearest to what was asked first
WIDER = (38.0, 46.0, 54.0)


def read(shot, actors, things):
    """The words of one shot with everything unusable replaced by the plain choice."""
    def word(name, allowed, usual):
        return shot.get(name) if shot.get(name) in allowed else usual

    size, other = word("size", SIZES, "full"), shot.get("with")
    other = other if other != shot.get("subject") and (other in actors or other in things) else None
    angle = word("angle", ANGLES, "three_quarter")
    if size == "detail" and other is None:
        size = "close"
    if angle == "over_shoulder" and (other is None or not actors[shot["subject"]]["human"]):
        angle = "three_quarter_back"
    end = word("end_size", SIZES, size)
    return {"size": size, "end": end if size != "detail" and end != "detail" else size, "with": other, "angle": angle,
            "side": word("side", ("left", "right"), None), "height": word("height", HEIGHTS, "eye"), "move": word("move", MOVES, "still")}


# --- small vectors ----------------------------------------------------------------------------------------------------
def _add(a, b, k=1.0):
    return [p + q * k for p, q in zip(a, b)]


def _mix(a, b, x):
    return [p + (q - p) * x for p, q in zip(a, b)]


def _flat(v, fallback=(0.0, 1.0)):
    length = math.hypot(v[0], v[2])
    return (v[0] / length, v[2] / length) if length > 1e-6 else fallback


def _turned(way, degrees):
    """A level direction turned to its own right, as SpatialDirector counts the right side of a body."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return way[0] * c - way[1] * s, way[1] * c + way[0] * s


def travel(t, start, end, ramp):
    """Bloodshot's crane_travel: the speed swells, stays even and dies away; no sudden start and no sudden stop."""
    if t <= start or t >= end:
        return 0.0 if t <= start else 1.0
    whole = end - start
    r, x = min(ramp, 0.5 * whole), t - start
    near = min(x, whole - x)
    a = near - 0.5 * r if near >= r else 0.5 * (near - r / math.pi * math.sin(near * math.pi / r))
    return a / (whole - r) if x < 0.5 * whole else 1.0 - a / (whole - r)


def _smooth(rows, sigma):
    """Gaussian average in time that keeps straight motion exact at both ends."""
    reach = max(1, math.ceil(2.5 * sigma))
    weights = [math.exp(-0.5 * (k / max(sigma, 1e-3)) ** 2) for k in range(-reach, reach + 1)]
    total, last = sum(weights), len(rows) - 1

    def at(n):
        if n < 0:
            return [2 * a - b for a, b in zip(rows[0], rows[min(-n, last)])]
        return rows[n] if n <= last else [2 * a - b for a, b in zip(rows[last], rows[max(0, 2 * last - n)])]

    return [[sum(w * v for w, v in zip(weights, column)) / total for column in zip(*(at(n + k) for k in range(-reach, reach + 1)))]
            for n in range(last + 1)]


# --- what is filmed ---------------------------------------------------------------------------------------------------
class Scene:
    """The performed action: where everybody is at every frame and what stands in the way at every moment."""

    def __init__(self, take, plan, motion, sees, inside):
        self.take, self.plan, self.bodies, self.sees, self.inside = take, plan, motion["bodies"], sees, inside
        self.fps, self.aspect = take["fps"], take["width"] / take["height"]
        self.ids = [actor["id"] for actor in plan["actors"]]
        self.props = {prop["id"]: prop for prop in take["props"]}
        never = 1.0e9
        ends = [min(plan["gone"].get(p["id"], never), plan["quiet"].get(p["id"], never)) for p in take["props"]]
        self.solids = [(solid, 0.0, ends[solid["prop"]]) for solid in plan["solids"]]
        self.solids += [(solid, extra["from"], never) for extra in plan["extra"] for solid in extra["solids"]]
        self.clear = {index for index, prop in enumerate(take["props"]) if prop.get("clear")}   # glass and seats hide nobody
        # Furniture and machines among the characters stand like the rest of the set; what somebody sits in hides nobody either.
        self.things, self.glass = set(), {index for index, prop in enumerate(take["props"]) if prop.get("glass")}
        people = [actor["actor"] for actor in plan["actors"] if actor["actor"]["human"]]
        for index, actor in enumerate(plan["actors"]):
            body = actor["actor"]
            if body["human"] or actor["moves"] != 0 or actor["carrier"] >= 0:
                continue
            self.things.add(index)
            reach = max(body["half"][0], body["half"][2])
            if body.get("glass") or reach < 1.5 and any(math.dist((p["center"][0], p["center"][2]), (body["center"][0], body["center"][2])) < reach for p in people):
                self.clear.add(~index)
            if body.get("glass"):
                self.glass.add(~index)
            self.solids += [(dict(solid, prop=~index), 0.0, actor["gone"]) for solid in body.get("solids") or [{"shape": "box", "center": body["center"], "half": body["half"], "yaw": body["yaw"]}]]
        self.standing = {}

    def body(self, index):
        return self.plan["actors"][index]["actor"]

    def row(self, index, frame):
        track = self.bodies[index]
        return track[min(len(track) - 1, max(0, frame))]

    def around(self, frame):
        """Solids that stand at this frame."""
        secs = frame / self.fps
        key = tuple(a <= secs < b for _, a, b in self.solids)
        if key not in self.standing:
            self.standing[key] = [solid for (solid, _, _), here in zip(self.solids, key) if here]
        return self.standing[key]

    def place(self, key, frame, near):
        """(centre, half sizes) of the other thing of a shot; of something big only the part next to the subject."""
        if key in self.ids:
            index = self.ids.index(key)
            return self.row(index, frame)[:3], self.body(index)["half"]
        prop = self.props[key]
        low, high = prop["low"], prop["high"]
        half = [(b - a) / 2 for a, b in zip(low, high)]
        point = [min(b - min(h, 0.5), max(a + min(h, 0.5), n)) for a, b, h, n in zip(low, high, half, near)]
        return point, [min(h, 0.5) for h in half]


def _heading(scene, shot, first, last):
    """Where the subject goes, or faces while it stands, at every frame of the shot, and how far it travels."""
    rows = [scene.row(shot["subject"], n) for n in range(first, last + 1)]
    steps = [[b - a for a, b in zip(p[:3], q[:3])] for p, q in zip(rows, rows[1:])] or [[0.0, 0.0, 0.0]]
    far = sum(math.hypot(step[0], step[2]) for step in steps)
    half = scene.body(shot["subject"])["half"]
    if far < 1.2 * max(half):
        # A person who turns is filmed for the way they face longest.
        total = [sum(row[3] for row in rows), 0.0, sum(row[5] for row in rows)]
        return [_flat(total, _flat(rows[-1][3:6]))] * len(rows), far
    # The smoothed speed, not single steps: a wreck that tumbles or a foot that slips turns no camera around.
    speeds = _smooth([[step[0], step[2]] for step in (steps[:1] + steps)], 0.45 * scene.fps)
    limit = 0.2 * max(math.hypot(*speed) for speed in speeds)
    ways = [_flat((speed[0], 0.0, speed[1])) if math.hypot(*speed) > max(limit, 1e-6) else None for speed in speeds]
    known = next((way for way in ways if way is not None), _flat(rows[0][3:6]))
    for n, way in enumerate(ways):
        known = ways[n] = way or known
    ways = _smooth([list(way) for way in ways], 0.35 * scene.fps)
    return [_flat((way[0], 0.0, way[1])) for way in ways], far


def _frame_of(scene, shot, words, size, frame, way):
    """What one size of shot has in frame at one moment: (centre, height of the picture, extra distance)."""
    body, row = scene.body(shot["subject"]), scene.row(shot["subject"], frame)
    half, centre = body["half"], row[:3]
    if size == "detail":
        point, extent = scene.place(words["with"], frame, centre)
        # The thing and the arm that reaches for it.
        chest = [centre[0], centre[1] + 0.4 * half[1], centre[2]]
        away = min(1.0, 0.3 / max(math.dist(point, chest), 1e-6))
        return _mix(point, chest, 0.6 * away), max(0.95 if body["human"] else 0.0, 3.2 * max(extent)), 0.0
    if body["human"]:
        tall = 2 * half[1]
        middle, span = [centre[0], centre[1] - half[1] + PERSON[size][0] * tall, centre[2]], PERSON[size][1] * tall
    else:
        middle, span = centre, THING[size] * 2 * max(half)
    if words["with"] is None or size == "close" or words["angle"] == "over_shoulder":
        return middle, span, 0.0
    # Two in the frame: both fit across it, and the nearer one is not closer than the shot asks.
    point, extent = scene.place(words["with"], frame, centre)
    gap = _add(point, centre, -1.0)
    across = abs(gap[0] * -way[1] + gap[2] * way[0]) + 1.6 * (max(half[0], half[2]) + max(extent[0], extent[2]))
    up = abs(gap[1]) + (span if size not in ("full", "medium") else 0.6 * span)
    need, limit = max(span, across / scene.aspect * 1.12, up), 3.0 * span
    share = 0.5 * min(1.0, limit / need)
    return ([middle[0] + gap[0] * share, middle[1] + gap[1] * share * 0.6, middle[2] + gap[2] * share], min(need, limit),
            abs(gap[0] * way[0] + gap[2] * way[1]) * share)


def _lift(scene, shot, size, height, centre, dist, floor):
    """Height of the camera over the centre of the frame."""
    body = scene.body(shot["subject"])
    if size == "detail":
        return dist * {"low": -0.2, "eye": 0.15, "high": 0.6}[height]
    if body["human"]:
        tall = 2 * body["half"][1]
        if height == "high":
            return 0.5 * dist
        if size == "close":
            return -0.28 * dist if height == "low" else 0.0
        return floor + tall * (0.3 if height == "low" else 0.84) - centre[1]
    return dist * {"low": -0.22, "eye": 0.12, "high": 0.5}[height]


def _path(scene, shot, words, choice, heading, far, frames):
    """Camera places and aims at the given frames: [(eye, aim)]."""
    turn, lens, height, squeeze, spin, moment = choice
    first, last = frames[0], frames[-1]
    secs = max((last - first) / scene.fps, 1e-3)
    body, half = scene.body(shot["subject"]), scene.body(shot["subject"])["half"]
    rides = words["move"] == "follow" and far >= 1.2 * max(half)
    middle = first + round(moment * (last - first))
    wide = math.tan(math.radians(lens) / 2)
    centre_row = scene.row(shot["subject"], middle)
    floor = centre_row[1] - half[1]

    if words["angle"] == "over_shoulder":
        tall, side = 2 * half[1], 1.0 if turn >= 0 else -1.0
        result = []
        for n in frames:
            me = scene.row(shot["subject"], n)[:3]
            other, extent = scene.place(words["with"], n, me)
            head = [other[0], other[1] + (0.62 * extent[1] if words["with"] in scene.ids else 0.0), other[2]]
            way = _flat(_add(head, me, -1.0), heading[0])
            right = _turned(way, 90.0)
            back = 0.47 * tall * (1.0 - (0.12 if words["move"] == "push_in" else 0.0) * travel(n / scene.fps, first / scene.fps, last / scene.fps, 0.3 * secs))
            eye = [me[0] - way[0] * back + right[0] * side * 0.25 * tall, me[1] + 0.40 * tall, me[2] - way[1] * back + right[1] * side * 0.25 * tall]
            result.append((eye, head))
        return _steady(result, scene, True, last - first)

    def seat(size, angle, frame, way, pull=1.0, up=0.0):
        """Offset of the camera from the centre of the frame, and that centre."""
        to = _turned(way, angle)
        # Fitted once for the whole sweep of the camera: a distance that follows the angle would pump.
        centre, span, extra = max((_frame_of(scene, shot, words, size, frame, _turned(way, seen)) for seen in sorted({ends[0][1], turn, ends[1][1]})),
                                  key=lambda fit: fit[1] + fit[2])
        dist = max(0.55, (span * squeeze / (2 * wide) + extra) * pull)
        rise = _lift(scene, shot, size, height, centre, dist, scene.row(shot["subject"], frame)[1] - half[1]) + up * dist
        level = math.sqrt(max(dist * dist - min(abs(rise), 0.9 * dist) ** 2, 0.04))
        return centre, [to[0] * level, rise, to[1] * level], dist, span

    # The move: one line between two framings, slow enough for the eye and for the video model.
    ends = [(words["size"], turn, 1.0, 0.0), (words["end"], turn, 1.0, 0.0)]
    if words["end"] == words["size"]:
        if words["move"] == "push_in":
            ends[1] = (words["size"], turn, 0.84, 0.0)
        elif words["move"] == "pull_back":
            ends[0] = (words["size"], turn, 0.84, 0.0)
    if words["move"] in ("arc", "orbit"):
        sweep = spin * (min(150.0, 26.0 * secs) if words["move"] == "orbit" else min(32.0, 9.0 * secs))
        ends = [(ends[0][0], turn - sweep / 2, *ends[0][2:]), (ends[1][0], turn + sweep / 2, *ends[1][2:])]
    if words["move"] == "rise":
        ends[1] = (*ends[1][:3], 0.45)
    fixed = heading[min(len(heading) - 1, middle - first)]
    a, b = (seat(size, angle, middle, fixed, pull, up) for size, angle, pull, up in ends)
    swift = max(0.55 * (2 * half[1] if body["human"] else 2 * max(half)), 0.02 * max(a[2], b[2]))
    share = min(1.0, swift * secs / max(abs(b[2] - a[2]), 1e-6))

    result, swing = [], far > 0.3 * a[3]
    for n in frames:
        turned = travel(n / scene.fps, first / scene.fps, last / scene.fps, 0.3 * secs)
        way = heading[min(len(heading) - 1, n - first)] if rides else fixed
        base = n if rides else middle
        x, angle = share * turned, ends[0][1] + (ends[1][1] - ends[0][1]) * turned
        p, q = (seat(size, angle, base, way, pull, up) for size, _, pull, up in ends)
        centre, dist, span = _mix(p[0], q[0], x), p[2] * (q[2] / p[2]) ** x, p[3] + (q[3] - p[3]) * x
        offset = _mix(p[1], q[1], x)
        scale = dist / max(math.sqrt(sum(v * v for v in offset)), 1e-6)
        eye = _add(centre, offset, scale)
        aim = centre
        if not rides and swing:   # a standing camera turns after somebody who leaves its frame
            aim = _mix(*(seat(size, angle, n, way, pull, up)[0] for size, _, pull, up in ends), x)
        if words["with"] is None:
            # Room in front of the face or the nose, not behind the back.
            to = _flat(_add(aim, eye, -1.0))
            right = _turned(to, 90.0)
            lead = (way[0] * right[0] + way[1] * right[1]) * 0.1 * span * scene.aspect
            aim = [aim[0] + right[0] * lead, aim[1], aim[2] + right[1] * lead]
        if not scene.take["space"]:
            eye[1] = max(eye[1], 0.3, floor + 0.3 if body["human"] else 0.3)
        result.append((eye, aim))
    return _steady(result, scene, rides or swing, last - first, 0.35 if rides else 0.22)


def _steady(path, scene, moving, span, secs=0.22):
    """A tripod head and a dolly have weight: no step or turn of the subject shakes the frame."""
    if not moving or len(path) < max(3, span):   # a few sample moments are judged as they are
        return path
    rows = _smooth([[*eye, *aim] for eye, aim in path], secs * scene.fps)
    return [(row[:3], row[3:]) for row in rows]


def _quality(scene, shot, words, path, frames):
    """Share of the shot in which the camera stands free and sees what the shot is about."""
    body, index, good = scene.body(shot["subject"]), shot["subject"], 0.0
    half, thin = body["half"], 0.5 * min(body["half"][0], body["half"][2])
    friends = {index} | ({scene.ids.index(words["with"])} if words["with"] in scene.ids else set())
    friends |= {n for n, actor in enumerate(scene.plan["actors"]) if actor["carrier"] in friends}
    before = None
    for n, (eye, aim) in zip(frames, path):
        solids, centre = scene.around(n), scene.row(index, n)[:3]
        opaque = [solid for solid in solids if solid.get("prop") not in scene.clear]
        if words["size"] == "detail":
            marks = [scene.place(words["with"], n, centre)[0]]
        elif words["angle"] == "over_shoulder":
            marks = [aim]
        else:
            marks = [[centre[0], centre[1] + rise * half[1], centre[2]] for rise in ((0.84, 0.35) if body["human"] else (0.0,))]
        room = min(0.25, 0.3 * math.dist(eye, marks[0]))
        mine = ~index   # a thing that is filmed is not in its own way
        solids, opaque = ([solid for solid in group if solid.get("prop") != mine] for group in (solids, opaque))
        if any(scene.inside(solid, eye, 0.6 if solid.get("prop") in scene.glass else room) for solid in solids):
            good -= 0.5
        elif before is None or scene.sees(opaque, before, eye, grow=0.0):
            open_to = sum(scene.sees(opaque, eye, mark, grow=0.02, thin=thin) for mark in marks) / len(marks)
            others = [(scene.row(m, n)[:3], max(a["actor"]["half"])) for m, a in enumerate(scene.plan["actors"]) if m not in friends and m not in scene.things]
            good += open_to * (0.25 if covered(eye, marks[0], others) else 1.0)
        before = eye
    return good / len(frames)


def covered(eye, mark, others):
    """Somebody else sits at the camera or right in front of it."""
    way = [q - p for p, q in zip(eye, mark)]
    length = sum(x * x for x in way) or 1.0
    for place, size in others:
        t = max(0.0, min(0.7, sum((p - e) * w for p, e, w in zip(place, eye, way)) / length))
        if math.dist(place, [e + w * t for e, w in zip(eye, way)]) < size * (1.8 - 1.4 * t):   # nearer means larger
            return True
    return False


def _line(scene, shot, words, heading, far, frame):
    """The line of action of a shot: between two people, or along the way of somebody who travels."""
    me, half = scene.row(shot["subject"], frame)[:3], scene.body(shot["subject"])["half"]
    if words["with"] in scene.ids:
        pair = sorted((shot["subject"], scene.ids.index(words["with"])))
        a, b = (scene.row(index, frame)[:3] for index in pair)
        return tuple(pair), a, _flat(_add(b, a, -1.0))
    return ((shot["subject"],), me, heading[len(heading) // 2]) if far >= 1.2 * max(half) else None


CALM = 1.7   # metres a second; up to here people only do what the storyboard already counts on


def _authored(shot, fps):
    """The storyboard's own camera at every frame of a shot as [eye, aim, lens], or None when it is not given in numbers."""
    raw = (shot or {}).get("raw") or {}
    if (raw.get("mode") or "metric") != "metric":
        return None
    try:
        keys = sorted([float(key["time_s"]), *(float(v) for v in key["position_m"]), *(float(v) for v in key["look_at_m"]), float(key["fov_y_deg"])] for key in raw["keyframes"])
    except (KeyError, TypeError, ValueError):
        return None
    if not keys or any(len(key) != 8 or not all(map(math.isfinite, key)) or not 5 <= key[7] <= 120 or math.dist(key[1:4], key[4:7]) < 0.05 for key in keys):
        return None
    rows = []
    for n in range(round(shot["start_s"] * fps), max(round(shot["end_s"] * fps), round(shot["start_s"] * fps) + 1) + 1):
        secs = min(keys[-1][0], max(keys[0][0], n / fps))
        after = next((k for k, key in enumerate(keys) if key[0] >= secs), len(keys) - 1)
        a, b = keys[max(0, after - 1)], keys[after]
        share = (secs - a[0]) / (b[0] - a[0]) if b[0] > a[0] else 1.0
        rows.append([p + (q - p) * share for p, q in zip(a[1:], b[1:])])
    return _smooth(rows, 0.1 * fps) if len(rows) > 3 else rows


def keep_storyboard(take, plan, sees, inside):
    """Where nobody does more than the storyboard counted on, its camera is the camera: the prompt describes this very picture.

    What the photographs added gives way to it. Returns {number of the shot: path} for `place`."""
    if not take.get("shots") or len(take["shots"]) != len(plan["shots"]):
        return {}
    calm = all(actor["moves"] == 0 or actor["actor"]["human"] and actor["speed"] <= CALM and not actor["smashes"] and actor["crash"] is None and actor["chase"] < 0
               for actor in plan["actors"]) and all(actor["fall"] > take["duration_s"] and actor["gone"] > take["duration_s"] for actor in plan["actors"])
    if not calm:
        return {}
    paths, in_the_way = {}, set()
    for number, shot in enumerate(take["shots"]):
        rows = _authored(shot, take["fps"])
        if rows is None:
            continue
        few = rows[::max(1, len(rows) // 16)]
        stuck = sum(any(inside(dict(solid, prop=-1), row[:3], 0.02) for prop in take["props"] if not prop.get("photo") for solid in prop["solids"]) for row in few)
        if stuck > 0.2 * len(few):
            continue   # it stands in a wall
        paths[number] = rows
        for index, prop in enumerate(take["props"]):
            if prop.get("photo") and not prop.get("far") and any(
                    inside(solid, row[:3], 0.35) or not sees([solid], row[:3], row[3:6], grow=0.05) for solid in prop["solids"] for row in few):
                in_the_way.add(index)
    for index in in_the_way:
        plan["quiet"][take["props"][index]["id"]] = 0.0
    return paths


def place(take, plan, motion, sees, inside):
    """Give every shot its camera path; returns notes about shots that stay partly hidden."""
    given = keep_storyboard(take, plan, sees, inside)
    scene, notes, sides, before = Scene(take, plan, motion, sees, inside), [], {}, None
    if given:
        notes.append("камера взята из раскадровки" if len(given) == len(plan["shots"]) else "камера из раскадровки: планы " + ", ".join(str(n + 1) for n in given))
    for number, shot in enumerate(plan["shots"]):
        if number in given:
            rows, first = given[number], round(shot["start"] * scene.fps)
            shot["fov"] = round(rows[0][6], 3)
            shot["keys"] = [[(first + n) / scene.fps, *(round(v, 4) for v in row)] for n, row in enumerate(rows) if n % 2 == 0 or n == len(rows) - 1]
            before = None
            continue
        words = shot["words"]
        first, last = round(shot["start"] * scene.fps), max(round(shot["end"] * scene.fps), round(shot["start"] * scene.fps) + 1)
        frames = list(range(first, last + 1))
        heading, far = _heading(scene, shot, first, last)
        line = _line(scene, shot, words, heading, far, frames[len(frames) // 2])
        usual, lens = ANGLES[words["angle"]], LENS[words["size"]]
        want = {"left": -1, "right": 1}.get(words["side"])
        shoulder = words["angle"] == "over_shoulder"
        sides_of = [1] if words["angle"] in ("front", "back") else [1, -1]
        offs = [0] if shoulder else [0, 12, -12, 25, -25, 45, -45, 70, -70]
        lenses = [lens] if shoulder else [lens, *(x for x in WIDER if x > lens + 1)]
        heights = ["eye"] if shoulder else [words["height"], *(h for h in ("eye", "high", "low") if h != words["height"])]
        # A standing camera waits at a point of the way; which one is best depends on what hides the rest of it.
        travels = far >= 1.2 * max(scene.body(shot["subject"])["half"])
        moments = [0.6, 0.8, 0.4, 0.95, 0.2] if travels and words["move"] != "follow" and not shoulder else [0.6]
        spins = [1, -1] if words["move"] in ("arc", "orbit") else [1]
        choices = sorted((abs(off) / 130 + 0.07 * a + 0.16 * b + (1 - squeeze) * 0.55 + 0.02 * (spin < 0) + 0.04 * c + 0.3 * bool(want and side != want),
                          (side * (usual + off), field, height, squeeze, -side * spin, moment))
                         for side in sides_of for off in offs for a, field in enumerate(lenses) for b, height in enumerate(heights)
                         for squeeze in ([1.0] if shoulder else [1.0, 0.8, 0.62]) for spin in spins for c, moment in enumerate(moments))
        count = max(12, (last - first) // 4) if words["move"] == "follow" and travels else 12
        few = sorted({first + round((last - first) * k / count) for k in range(count + 1)})
        best = None
        for cost, choice in choices[:TRIES]:
            if best is not None and 1.0 - cost <= best[1]:
                break   # even a perfect view from here would not win
            path = _path(scene, shot, words, choice, heading, far, few)
            eye, aim = path[len(path) // 2]
            if line is not None and words["angle"] not in ("front", "back"):
                key, origin, way = line
                if key in sides and ((eye[0] - origin[0]) * -way[1] + (eye[2] - origin[2]) * way[0]) * sides[key] < 0:
                    cost += 0.2   # the camera stays on its side of the line of action
            ray = _flat(_add(eye, aim, -1.0))
            if before and before[0] == (shot["subject"], words["size"]) and before[1][0] * ray[0] + before[1][1] * ray[1] > math.cos(math.radians(28)):
                cost += 0.1   # a cut to nearly the same view looks like a mistake
            quality = _quality(scene, shot, words, path, few)
            if best is None or quality - cost > best[1]:
                best = quality, quality - cost, choice, ray, eye
        quality, _, choice, ray, eye = best
        # Everything is judged on a few moments and drawn on every second frame.
        rows = frames[::2] if frames[-1] in frames[::2] else [*frames[::2], frames[-1]]
        path = _path(scene, shot, words, choice, heading, far, frames)
        shot["fov"] = choice[1]
        if shoulder:
            shot["fov"] = _shoulder_lens(scene, shot, words, path, frames)
        shot["keys"] = [[n / scene.fps, *(round(v, 4) for v in (*path[n - first][0], *path[n - first][1])), shot["fov"]] for n in rows]
        if line is not None:
            key, origin, way = line
            across = (eye[0] - origin[0]) * -way[1] + (eye[2] - origin[2]) * way[0]
            sides.setdefault(key, across)
        before = (shot["subject"], words["size"]), ray
        if quality < 0.6:
            notes.append(f"план {number + 1}: тесно, героя видно не всё время")
    return notes


def _shoulder_lens(scene, shot, words, path, frames):
    """A lens that shows the person over the shoulder from the chest up."""
    k = len(frames) // 2
    _, extent = scene.place(words["with"], frames[k], path[k][0])
    share = {"close": 0.5, "medium": 0.8}.get(words["size"], 1.1)
    field = math.degrees(2 * math.atan(share * extent[1] / max(math.dist(*path[k]), 0.3)))
    return round(min(46.0, max(20.0, field)), 2)


# --- the storyboard's own camera in the same words --------------------------------------------------------------------
def _facing(actor, rows, spots, secs):
    """Where the storyboard has somebody stand and face at a moment: (place, level direction)."""
    place, way = list(actor["center"]), (math.sin(math.radians(actor["yaw"])), math.cos(math.radians(actor["yaw"])))
    for _, end, kind, details in rows:
        if end > secs:
            break
        try:
            if kind == "move_to":
                x, z = (float(v) for v in details["position_m"])
                way, place = _flat([x - place[0], 0.0, z - place[2]], way), [x, place[1], z]
            elif kind == "turn":
                way = math.sin(math.radians(float(details["angle_deg"]))), math.cos(math.radians(float(details["angle_deg"])))
            elif kind == "face_target":
                way = _flat(_add(spots[details["target_id"]], place, -1.0), way)
        except (KeyError, TypeError, ValueError):
            continue
    return place, way


def _named(eye, look, field, actors):
    """(actor, size, angle, side, height) of what one camera position shows, or None."""
    ahead = _add(look, eye, -1.0)
    length = math.sqrt(sum(v * v for v in ahead)) or 1.0
    best = None
    for actor, place, way in actors:
        half = actor["half"]
        for rise in ((0.8, 0.4, 0.0) if actor["human"] else (0.0,)):
            to = _add([place[0], place[1] + rise * half[1], place[2]], eye, -1.0)
            depth = sum(p * q for p, q in zip(to, ahead)) / length
            away = math.sqrt(max(sum(v * v for v in to) - depth * depth, 0.0))
            if depth > 0.1 and away < depth * math.tan(math.radians(field) / 2) * 1.5 and (best is None or away / depth < best[0] - 0.03):
                best = away / depth, actor, place, way, depth
    if best is None:
        return None
    _, actor, place, way, depth = best
    span = 2 * depth * math.tan(math.radians(field) / 2)
    table = {k: v[1] for k, v in PERSON.items()} if actor["human"] else THING
    unit = 2 * actor["half"][1] if actor["human"] else 2 * max(actor["half"])
    size = min(table, key=lambda name: abs(math.log(span / unit / table[name])))
    to = _flat(_add(eye, place, -1.0), way)
    angle = math.degrees(math.atan2(-to[0] * way[1] + to[1] * way[0], to[0] * way[0] + to[1] * way[1]))
    name = min((k for k in ANGLES if k != "over_shoulder"), key=lambda k: abs(ANGLES[k] - abs(angle)))
    slope = (eye[1] - look[1]) / length
    return actor, size, name, "right" if angle > 0 else "left", "high" if slope > 0.3 else "low" if slope < -0.12 else "eye", angle


def words_of(raw, take, start, end):
    """A shot of the storyboard's camera block said in the words of `read`, without one coordinate."""
    people = {actor["id"]: actor for actor in take["actors"]}
    spots = {item["id"]: item["center"] for item in take["props"] + take["openings"] + take["actors"]}
    mode = raw.get("mode") or "metric"
    said = lambda key: f"{people[key]['name']} ({key})"
    try:
        if mode == "ots":
            size = {"medium": "medium"}.get(raw.get("framing"), "close")
            words = f"subject {said(raw['foreground_id'])}, with {said(raw['target_id'])}, angle over_shoulder, size {size}"
            words += f", side {raw['side']}" if raw.get("side") in ("left", "right") else ""
            return words + (", move push_in" if raw.get("movement") in ("slow_push_in", "slow_zoom_in") else ", move still")
        keys = sorted(raw.get("keyframes") or [], key=lambda key: float(key["time_s"]))
        if mode == "subject_relative":
            actor, asked = people[raw["subject"]["char_id"]], raw["subject"]
            looks = []
            for key in (keys[0], keys[-1]):
                near, up = float(key["distance_m"]), math.radians(float(key.get("vertical_angle_deg") or 0.0))
                turn = ANGLES[{"frontal": "front", "profile": "side"}.get(asked.get("view"), asked.get("view"))] * (-1 if asked.get("side") == "left" else 1)
                to = _turned((0.0, 1.0), turn)
                place = [0.0, 0.0, 0.0]
                aim = [0.0, actor["half"][1] * 0.6 if actor["human"] else 0.0, 0.0]
                eye = [to[0] * near * math.cos(up), aim[1] + near * math.sin(up), to[1] * near * math.cos(up)]
                looks.append((_named(eye, aim, float(key.get("fov_y_deg") or 50.0), [(actor, place, (0.0, 1.0))]), eye, aim))
        else:
            held = {actor["id"] for actor in take["actors"] if actor.get("held_by")}
            looks = []
            for key in (keys[0], keys[-1]):
                # The facing of the middle of the shot names the angle for the whole of it.
                there = [(actor, *_facing(actor, take["authored"].get(actor["id"], []), spots, (start + end) / 2)) for actor in take["actors"] if actor["id"] not in held]
                eye, aim = ([float(v) for v in key[name]] for name in ("position_m", "look_at_m"))
                looks.append((_named(eye, aim, float(key.get("fov_y_deg") or 50.0), there), eye, aim))
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return ""
    (one, eye, _), (two, eye_two, _) = looks
    main = two or one
    if main is None:
        return "shows the place, nobody is in the middle of the frame"
    actor, size, angle, side, height, turned = main
    words = [f"subject {said(actor['id'])}"]
    if one is not None and one[0] is not actor:
        words.insert(0, f"it begins on {said(one[0]['id'])}")
        one = None
    first = one or main
    words += [f"size {first[1]}"] + ([f"end_size {size}"] if first[1] != size else []) + [f"angle {angle}"]
    words += [f"side {side}"] if angle not in ("front", "back") else []
    words.append(f"height {height}")
    near, far = (math.dist(place, aim) for _, place, aim in looks)
    swing = abs((turned - first[5] + 180) % 360 - 180)
    if first[1] != size:
        order = list(PERSON)
        words.append("move push_in" if order.index(size) > order.index(first[1]) else "move pull_back")
    elif swing > 60:
        words.append("move orbit")
    elif swing > 12:
        words.append("move arc")
    elif math.dist(eye, eye_two) > 1.5 * max(actor["half"]) and abs(far - near) < 0.25 * near:
        words.append("move follow")
    elif far < 0.93 * near:
        words.append("move push_in")
    elif far > 1.07 * near:
        words.append("move pull_back")
    else:
        words.append("move still")
    return ", ".join(words)
