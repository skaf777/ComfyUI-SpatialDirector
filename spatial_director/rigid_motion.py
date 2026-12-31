"""Authored rigid-object tracks and their composition with character motion."""

import copy
import math
from types import SimpleNamespace

from .projection import _ray_box


def _number(value, where):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{where} must be a finite number")
    return float(value)


def basis(yaw, pitch, roll):
    a, b, c = map(math.radians, (yaw, pitch, roll))
    cy, sy, cp, sp, cr, sr = math.cos(a), math.sin(a), math.cos(b), math.sin(b), math.cos(c), math.sin(c)
    return ((cy*cr-sy*sp*sr, cp*sr, -sy*cr-cy*sp*sr),
            (-cy*sr-sy*sp*cr, cp*cr, sy*sr-cy*sp*cr),
            (sy*cp, sp, cy*cp))


class RigidTrack:
    def __init__(self, entity, raw, duration):
        self.entity = entity
        keys = raw.get("keyframes")
        if not isinstance(keys, list) or not keys:
            raise ValueError(f"object_tracks {entity.key}: keyframes must be a nonempty array")
        self.keys = []
        previous = -1.0
        for i, key in enumerate(keys):
            where = f"object_tracks {entity.key} keyframes[{i}]"
            if not isinstance(key, dict):
                raise ValueError(f"{where} must be an object")
            t = _number(key.get("time_s"), where + ".time_s")
            if t < 0 or t > duration or t <= previous:
                raise ValueError(f"{where}.time_s must increase within the take")
            point = key.get("center_m")
            if not isinstance(point, list) or len(point) != 3:
                raise ValueError(f"{where}.center_m must contain three numbers")
            row = (t, tuple(_number(x, where + ".center_m") for x in point),
                   *(_number(key.get(name), where + "." + name) for name in ("yaw_deg", "pitch_deg", "roll_deg")))
            self.keys.append(row)
            previous = t
        first = self.keys[0]
        if abs(first[0]) > 1e-9 or any(abs(a-b) > .001 for a, b in zip(first[1], entity.center)):
            raise ValueError(f"object_tracks {entity.key} initial time or center_m disagrees with SCENE_JSON")
        for value, expected, field in zip(first[2:], (entity.orientation_deg, entity.pitch_deg, entity.roll_deg), ("yaw_deg", "pitch_deg", "roll_deg")):
            if abs((value-expected+180) % 360-180) > .01:
                raise ValueError(f"object_tracks {entity.key} initial {field} disagrees with SCENE_JSON")
        self.segments = [SimpleNamespace(start_s=a[0], end_s=b[0]) for a, b in zip(self.keys, self.keys[1:])]
        self.has_movement = len(self.keys) > 1
        self.has_turn = self.has_movement

    def values_at(self, t):
        if t <= self.keys[0][0]:
            return self.keys[0][1:]
        for a, b in zip(self.keys, self.keys[1:]):
            if t <= b[0]:
                f = (t-a[0])/(b[0]-a[0])
                return (tuple(x+f*(y-x) for x,y in zip(a[1],b[1])), *(x+f*(y-x) for x,y in zip(a[2:],b[2:])))
        return self.keys[-1][1:]

    def entity_at(self, t):
        center, yaw, pitch, roll = self.values_at(t)
        entity = copy.copy(self.entity)
        entity.center = center
        entity.orientation_deg, entity.pitch_deg, entity.roll_deg = yaw, pitch, roll
        entity.right, entity.up, entity.forward = basis(yaw, pitch, roll)
        return entity


class SeatTrack(RigidTrack):
    """A chair carried by the turns of the person sitting in it.

    The chair turns about the person by the same angle at every moment. Its keyframes hold only
    the start and the end of each turn, so the written track stays short.
    """

    def __init__(self, entity, occupant, duration):
        self.scene_pose = (tuple(entity.center), entity.orientation_deg, entity.pitch_deg, entity.roll_deg)
        self.pivot = occupant.entity.center
        # After the person has walked away the chair stays as they left it.
        leaves = min((move.start_s for move in occupant.moves()), default=math.inf)
        self.turns = [turn for turn in occupant.turns() if turn.start_s < leaves]
        times = sorted({0.0} | {t for turn in self.turns for t in (turn.start_s, turn.end_s)})
        keyframes = []
        for t in times:
            center, yaw, pitch, roll = self.values_at(t)
            keyframes.append({"time_s": round(t, 6), "center_m": [round(value, 4) for value in center],
                              "yaw_deg": round(yaw, 3), "pitch_deg": pitch, "roll_deg": roll})
        self.document = {"char_id": entity.key, "keyframes": keyframes}
        super().__init__(entity, self.document, duration)

    def values_at(self, t):
        center, yaw, pitch, roll = self.scene_pose
        turned = sum(turn.turned_at(t) for turn in self.turns)
        x, z = center[0] - self.pivot[0], center[2] - self.pivot[2]
        c, s = math.cos(math.radians(turned)), math.sin(math.radians(turned))
        return ((self.pivot[0] + x * c + z * s, center[1], self.pivot[2] - x * s + z * c),
                yaw + turned, pitch, roll)


class HeldTrack(RigidTrack):
    """A thing in a person's hands or on them: it keeps its place on the body while the person walks and turns.

    The pose is exact at every moment. The written keyframes are only those that linear interpolation needs.
    """

    STEP_S, TOLERANCE = 0.1, (0.05, 0.05, 0.05, 8.0)

    def __init__(self, entity, holder, duration):
        self.scene_pose = (tuple(entity.center), entity.orientation_deg, entity.pitch_deg, entity.roll_deg)
        self.holder = holder
        self.start = holder.state_at(0.0)
        times = {0.0}
        for segment in holder.segments:
            steps = max(1, math.ceil((segment.end_s - segment.start_s) / self.STEP_S))
            times.update(segment.start_s + (segment.end_s - segment.start_s) * i / steps for i in range(steps + 1))
        rows, yaw = [], entity.orientation_deg
        for t in sorted(times):
            center, angle, _, _ = self.values_at(t)
            yaw = _shortest(yaw, angle)
            rows.append((t, *center, yaw))
        keyframes = [{"time_s": round(row[0], 6), "center_m": [round(value, 4) for value in row[1:4]],
                      "yaw_deg": round(row[4], 3), "pitch_deg": entity.pitch_deg, "roll_deg": entity.roll_deg}
                     for row in self._needed(rows)]
        self.document = {"char_id": entity.key, "keyframes": keyframes}
        super().__init__(entity, self.document, duration)

    @classmethod
    def _needed(cls, rows):
        kept, spans = {0, len(rows) - 1}, [(0, len(rows) - 1)]
        while spans:
            a, b = spans.pop()
            worst = max(((max(abs(rows[a][k] + (rows[b][k] - rows[a][k]) * (rows[n][0] - rows[a][0]) / (rows[b][0] - rows[a][0])
                                  - rows[n][k]) / cls.TOLERANCE[k - 1] for k in range(1, 5)), n) for n in range(a + 1, b)),
                        default=(0.0, None))
            if worst[0] > 1.0:
                kept.add(worst[1])
                spans += [(a, worst[1]), (worst[1], b)]
        return [rows[n] for n in sorted(kept)]

    def values_at(self, t):
        center, yaw, pitch, roll = self.scene_pose
        (origin, before), (position, angle) = self.start, self.holder.state_at(t)
        turned = (angle - before + 180.0) % 360.0 - 180.0
        x, z = center[0] - origin[0], center[2] - origin[2]
        c, s = math.cos(math.radians(turned)), math.sin(math.radians(turned))
        return ((position[0] + x * c + z * s, center[1] + position[1] - origin[1], position[2] - x * s + z * c),
                yaw + turned, pitch, roll)


TURN_RATE_DEG_S = 240.0  # same body turn rate as walking characters


def _shortest(current, target):
    """Continue ``current`` to ``target`` along the shorter arc, without wrapping."""
    return current + ((target - current + 180.0) % 360.0 - 180.0)


def _read_rigid_command(index, action, entity, by_id, duration):
    where = f"character_actions[{index}]"
    start, end = action.get("start_s"), action.get("end_s")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in (start, end)):
        raise ValueError(f"{where}: start_s and end_s must be numbers")
    # Times outside the take are brought back inside it.
    start, end = max(0.0, float(start)), min(float(end), float(duration))
    if end <= start:
        raise ValueError(f"{where}: its time interval lies outside the take")
    kind = action.get("action")
    command = {"where": where, "kind": kind, "start": start, "end": end, "order": index}
    if kind == "turn":
        angle = action.get("angle_deg")
        if isinstance(angle, bool) or not isinstance(angle, (int, float)) or not math.isfinite(angle):
            raise ValueError(f"{where}: angle_deg must be finite")
        command["angle"] = float(angle)
    elif kind in ("face_target", "approach"):
        target = by_id.get(action.get("target_id"))
        if target is None or not target.present or target is entity:
            raise ValueError(f"{where}: target is missing, absent or self")
        command["target"] = tuple(float(value) for value in target.center)
        if kind == "approach":
            distance = action.get("distance_m")
            if (isinstance(distance, bool) or not isinstance(distance, (int, float))
                    or not math.isfinite(distance) or distance < 0):
                raise ValueError(f"{where}: distance_m must be a nonnegative finite number")
            command["distance"] = float(distance)
    elif kind == "move_to":
        point = action.get("position_m")
        if (not isinstance(point, (list, tuple)) or len(point) not in (2, 3)
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in point)):
            raise ValueError(f"{where}: position_m must be [x, z] or [x, y, z] metres")
        command["point"] = tuple(float(value) for value in point)
    else:
        raise ValueError(f"{where}: unsupported action {kind!r}")
    return command


def rigid_actions_to_tracks(entities, document, duration):
    """Let character_actions drive OBJECT subjects exactly as they drive people.

    A rigid subject is a character of its scene. Its actions are compiled into the
    standard object_tracks keyframes, so every later stage sees ordinary rigid motion.
    The camera document is updated in place; returns notes for DIAGNOSTICS.
    """
    from .character_motion import seat_of, yaw as body_yaw
    actions = document.get("character_actions")
    if not isinstance(actions, list) or not actions:
        return []
    by_id = {entity.key: entity for entity in entities}
    tracks = document.get("object_tracks")
    authored = {raw.get("char_id") for raw in tracks if isinstance(raw, dict)} if isinstance(tracks, list) else set()
    notes, remaining, grouped = [], [], {}
    moving = {action.get("char_id") for action in actions if isinstance(action, dict)} - authored
    for index, action in enumerate(actions):
        entity = by_id.get(action.get("char_id")) if isinstance(action, dict) else None
        if (entity is not None and entity.is_human and entity.present
                and action.get("action") in ("turn", "face_target")):
            # A person whose chair has its own commands rides on it, so their turn belongs to the chair too.
            seat = seat_of(entity, entities)
            if seat is not None and seat.key in moving:
                action = {**action, "char_id": seat.key}
                angle = action.get("angle_deg")
                if isinstance(angle, (int, float)) and not isinstance(angle, bool):
                    action["angle_deg"] = angle + seat.orientation_deg - body_yaw(entity)
                notes.append(f"character_actions[{index}] for {entity.key!r} is performed together with {seat.key!r}")
                entity = seat
        if entity is None or not entity.is_rigid or not entity.present:
            remaining.append(action)
        elif entity.key in authored:
            notes.append(f"character_actions[{index}] for {entity.key!r} ignored: this subject already has an authored object_tracks entry")
        else:
            grouped.setdefault(entity.key, []).append((index, action))
    if not grouped and len(remaining) == len(actions):
        return notes
    built = []
    for key, entries in grouped.items():
        entity = by_id[key]
        center0 = tuple(float(value) for value in entity.center)
        yaw0, pitch0, roll = float(entity.orientation_deg), float(entity.pitch_deg), float(entity.roll_deg)
        commands = []
        for index, action in entries:
            try:
                commands.append(_read_rigid_command(index, action, entity, by_id, duration))
            except ValueError as error:
                notes.append(f"{error}; this action is ignored")
        commands.sort(key=lambda item: (item["start"], item["order"]))

        # Position and orientation are independent channels: a subject may travel and turn at
        # the same time. Inside one channel a later action takes over from wherever the
        # subject is at that moment.
        def value_at(segments, t, initial):
            value = initial
            for start, end, origin, goal in segments:
                if t < start:
                    break
                f = 1.0 if t >= end else (t - start) / (end - start)
                value = tuple(a + (b - a) * f for a, b in zip(origin, goal))
            return value

        def take_over(segments, start, end, goal, initial):
            origin = value_at(segments, start, initial)
            for i, (s0, e0, a, b) in enumerate(segments):
                if e0 > start:
                    segments[i] = (s0, start, a, value_at([(s0, e0, a, b)], start, a))
            segments[:] = [segment for segment in segments if segment[1] > segment[0]]
            if end > start:
                segments.append((start, end, origin, goal))
            return origin

        moves, turns = [], []
        for command in commands:
            start, end = command["start"], command["end"]
            if command["kind"] in ("move_to", "approach"):
                here = value_at(moves, start, center0)
                if command["kind"] == "move_to":
                    point = command["point"]
                    goal = (point[0], here[1], point[1]) if len(point) == 2 else point
                else:
                    offset = tuple(a - b for a, b in zip(command["target"], here))
                    length = math.sqrt(sum(value * value for value in offset))
                    if length <= command["distance"] + 1e-9:
                        continue
                    scale = (length - command["distance"]) / length
                    goal = tuple(c + o * scale for c, o in zip(here, offset))
                travel = tuple(g - c for g, c in zip(goal, here))
                length = math.sqrt(sum(value * value for value in travel))
                if length <= 1e-9:
                    continue
                take_over(moves, start, end, goal, center0)
                # Like a walking character, the subject turns toward its direction of travel.
                yaw, pitch = value_at(turns, start, (yaw0, pitch0))
                new_yaw = _shortest(yaw, math.degrees(math.atan2(travel[0], travel[2])))
                new_pitch = math.degrees(math.asin(max(-1.0, min(1.0, travel[1] / length))))
                turn_time = min((end - start) / 2, max(abs(new_yaw - yaw), abs(new_pitch - pitch)) / TURN_RATE_DEG_S)
                if turn_time > 1e-3:
                    take_over(turns, start, start + turn_time, (new_yaw, new_pitch), (yaw0, pitch0))
            else:
                yaw, pitch = value_at(turns, start, (yaw0, pitch0))
                if command["kind"] == "turn":
                    target_yaw = command["angle"]
                else:
                    here = value_at(moves, end, center0)
                    offset = tuple(a - b for a, b in zip(command["target"], here))
                    if math.hypot(offset[0], offset[2]) <= 1e-9:
                        continue
                    target_yaw = math.degrees(math.atan2(offset[0], offset[2]))
                take_over(turns, start, end, (_shortest(yaw, target_yaw), pitch), (yaw0, pitch0))
        times = sorted({0.0} | {round(t, 6) for segment in moves + turns for t in segment[:2]})
        keys = []
        for t in times:
            if keys and t - keys[-1][0] < 1e-4:
                continue
            yaw, pitch = value_at(turns, t, (yaw0, pitch0))
            keys.append((t, value_at(moves, t, center0), yaw, pitch, roll))
        if len(keys) > 1:
            built.append({"char_id": key, "keyframes": [
                {"time_s": t, "center_m": [round(value, 6) for value in c], "yaw_deg": y, "pitch_deg": p, "roll_deg": r}
                for t, c, y, p, r in keys]})
            notes.append(f"character_actions for OBJECT subject {key!r} were compiled into object_tracks ({len(keys)} keyframes)")
    document["character_actions"] = remaining
    if built:
        document["object_tracks"] = (list(tracks) if isinstance(tracks, list) else []) + built
    return notes


def _repair_track(entity, raw, duration, notes):
    """Bring an authored track into the form RigidTrack requires; None when nothing usable remains."""
    keys = raw.get("keyframes")
    scene_pose = (tuple(float(value) for value in entity.center), float(entity.orientation_deg),
                  float(entity.pitch_deg), float(entity.roll_deg))
    finite = lambda v: not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)
    rows = {}
    angles = list(scene_pose[1:])
    for key in keys if isinstance(keys, list) else ():
        if not isinstance(key, dict) or not finite(key.get("time_s")):
            continue
        point = key.get("center_m")
        if not isinstance(point, (list, tuple)) or len(point) != 3 or not all(finite(v) for v in point):
            continue
        t = float(key["time_s"])
        if t < 0 or t > duration:
            continue
        rows[round(t, 6)] = (tuple(float(v) for v in point), key)
    cleaned = []
    for t in sorted(rows):
        point, key = rows[t]
        angles = [float(key[name]) if finite(key.get(name)) else angles[i]
                  for i, name in enumerate(("yaw_deg", "pitch_deg", "roll_deg"))]
        cleaned.append((t, point, *angles))
    if not cleaned:
        notes.append(f"object_tracks entry for {entity.key!r} ignored: it has no usable keyframes")
        return None
    # The scene's Blocking Map pose is the authority for the first moment of the take.
    first = cleaned[0]
    differs = (any(abs(a - b) > .001 for a, b in zip(first[1], scene_pose[0]))
               or any(abs((a - b + 180) % 360 - 180) > .01 for a, b in zip(first[2:], scene_pose[1:])))
    if first[0] > 1e-9:
        cleaned.insert(0, (0.0, *scene_pose))
    elif differs:
        cleaned[0] = (0.0, *scene_pose)
        notes.append(f"object_tracks for {entity.key!r}: the first keyframe was set to the pose given by SCENE_JSON")
    return {"char_id": entity.key, "keyframes": [
        {"time_s": t, "center_m": list(c), "yaw_deg": y, "pitch_deg": p, "roll_deg": r} for t, c, y, p, r in cleaned]}


HULL_STEP_DEG = 2.0  # a turning hull is swept in steps no larger than this


def _hull_crossed(track, start_s, end_s, camera_a, camera_b, margin):
    """Does the camera path between two times touch the object's real oriented box?

    The path is measured in the object's own axes, so its travel and turn are both included.
    A bounding sphere is not used: around a long hull it is mostly empty space.
    """
    first, last = track.values_at(start_s), track.values_at(end_s)
    turn = max(abs(y - x) for x, y in zip(first[1:], last[1:]))
    steps = max(1, math.ceil(turn / HULL_STEP_DEG))
    hull = SimpleNamespace(center=(0.0, 0.0, 0.0), right=(1.0, 0.0, 0.0), up=(0.0, 1.0, 0.0),
                           forward=(0.0, 0.0, 1.0), half=tuple(value + margin for value in track.entity.half))
    previous = None
    for index in range(steps + 1):
        f = index / steps
        entity = track.entity_at(start_s + (end_s - start_s) * f)
        offset = tuple(a + (b - a) * f - c for a, b, c in zip(camera_a, camera_b, entity.center))
        local = tuple(sum(x * y for x, y in zip(offset, axis))
                      for axis in (entity.right, entity.up, entity.forward))
        if previous is not None:
            hit = _ray_box(previous, tuple(b - a for a, b in zip(previous, local)), hull)
            if hit is not None and hit <= 1.0:
                return True
        previous = local
    return False


class CombinedMotion:
    def __init__(self, entities, actions, raw_tracks, duration):
        from .character_motion import CharacterMotion
        skipped_tracks = []
        if not isinstance(raw_tracks, list):
            skipped_tracks.append("object_tracks is not an array; it is ignored")
            raw_tracks = []
        self.entities = entities
        self.rigid = {}
        self.clean_tracks = []
        by_id = {entity.key: entity for entity in self.entities}
        for raw in raw_tracks:
            if not isinstance(raw, dict):
                skipped_tracks.append("an object_tracks entry is not an object; it is ignored")
                continue
            key = raw.get("char_id")
            entity = by_id.get(key)
            if entity is None or not entity.is_rigid or not entity.present or key in self.rigid:
                # Drop only the unusable track and report it; the rest of the take stays valid.
                reason = ('unknown char_id' if entity is None else
                          'subject is not present in the take' if not entity.present else
                          'subject is not an OBJECT' if not entity.is_rigid else 'duplicate track')
                skipped_tracks.append(f'object_tracks entry for {key!r} ignored: {reason}')
                continue
            try:
                repaired = _repair_track(entity, raw, duration, skipped_tracks)
                if repaired is not None:
                    self.rigid[key] = RigidTrack(entity, repaired, duration)
                    self.clean_tracks.append(repaired)
            except ValueError as error:
                skipped_tracks.append(f"object_tracks entry for {key!r} ignored: {error}")
        self.human = CharacterMotion(entities, actions, duration, rigid_tracks=self.rigid)
        for key, person in self.human.turned_seats.items():
            if key not in self.rigid:  # the storyboard's own track for the chair has priority
                seat = SeatTrack(by_id[key], self.human.timelines[person], duration)
                self.rigid[key] = seat
                self.clean_tracks.append(seat.document)
        for key, holder in self.human.carried_objects().items():
            if key not in self.rigid:
                item = HeldTrack(by_id[key], holder, duration)
                self.rigid[key] = item
                self.clean_tracks.append(item.document)
        self.results = self.human.results
        self.skipped = skipped_tracks + list(self.human.skipped)
        self.timelines = dict(self.human.timelines)
        self.timelines.update(self.rigid)

    def entities_at_uncached(self, t):
        return [self.rigid[e.key].entity_at(t) if e.key in self.rigid else e for e in self.human.entities_at_uncached(t)]

    def entities_at(self, t):
        return self.entities_at_uncached(t)

    def signature_at(self, t):
        return tuple((e.key, *e.center, (e.orientation_deg if e.is_rigid else math.degrees(math.atan2(e.forward[0], e.forward[2]))), e.pitch_deg, e.roll_deg, e.present, *e.half)
                     for e in self.entities_at_uncached(t) if e.is_character)

    def collision_entities(self):
        return [e for e in self.human.collision_entities() if e.key not in self.rigid]

    def camera_clear(self, position, t, margin=.02):
        return all(not entity.is_human or not entity.present or not self.human._inside_box(position, entity, margin)
                   for entity in self.human.entities_at_uncached(t)) and all(
            _ray_box(position, (0, 0, 0), track.entity_at(t)) is None for track in self.rigid.values())

    def camera_path_clear(self, samples, margin=.02):
        if not self.human.camera_path_clear(samples, margin):
            return False
        if not all(self.camera_clear(p, t, margin) for t, p in samples):
            return False
        for (t0, p0), (t1, p1) in zip(samples, samples[1:]):
            if t1 <= t0:
                continue
            for track in self.rigid.values():
                times = [t0] + [key[0] for key in track.keys if t0 < key[0] < t1] + [t1]
                for a, b in zip(times, times[1:]):
                    camera_a = tuple(p0[i] + (p1[i]-p0[i])*(a-t0)/(t1-t0) for i in range(3))
                    camera_b = tuple(p0[i] + (p1[i]-p0[i])*(b-t0)/(t1-t0) for i in range(3))
                    if _hull_crossed(track, a, b, camera_a, camera_b, margin):
                        return False
        return True
