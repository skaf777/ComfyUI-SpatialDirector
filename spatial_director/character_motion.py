"""Character orientation and take-relative movement shared by every renderer consumer.

A character action either turns the mannequin in place or moves it through the scene.
Movement reuses the deterministic A* search in navigation.py, keeps the body inside the
mannequin's enclosing radius and follows a bounded, physically plausible speed profile.
The resulting position and orientation are the single timeline used by the previs, the
ID buffers, the scene projection, the orientation report, the compiler and the debug map.

Callers must not present this module as a full animation system: the previs moves the
existing mannequins spatially and does not animate a skeleton.
"""

import bisect
import copy
import math
from dataclasses import dataclass

from .navigation import SAFETY_GAP, find_path, nearest_reachable, obstacles_for, segment_clear

# Comfortable walking pace and acceleration. A move whose interval is too short for the
# distance is shortened instead of being played back at an unnatural speed.
MAX_SPEED_M_S = 1.6
ACCELERATION_M_S2 = 2.0
# Body turn-in while walking. The radius used for collisions encloses every yaw, so this
# only affects what the camera sees, never whether a route is safe.
HEADING_RATE_DEG_S = 240.0
HEADING_STEP_S = 1.0 / 48.0
TRAJECTORY_STEP_S = 0.1

POSITION_EPSILON = 1e-9
TIME_EPSILON = 1e-9


def yaw(entity):
    return math.degrees(math.atan2(entity.forward[0], entity.forward[2])) % 360.0


def shortest_turn(start_deg, end_deg):
    """Signed shortest angular displacement; an exact half-turn chooses -180."""
    return (end_deg - start_deg + 180.0) % 360.0 - 180.0


def face_angle(source, target):
    dx = target.center[0] - source.center[0]
    dz = target.center[2] - source.center[2]
    if math.hypot(dx, dz) < 1e-9:
        raise ValueError("cannot face a target at the same horizontal position")
    return math.degrees(math.atan2(dx, dz)) % 360.0


def transformed_entity(entity, position, angle):
    """Return a separate Entity preserving identity metadata and dimensions."""
    result = copy.copy(entity)
    angle = math.radians(angle)
    result.center = tuple(position)
    result.right = (math.cos(angle), 0.0, -math.sin(angle))
    result.forward = (math.sin(angle), 0.0, math.cos(angle))
    return result

SEAT_MAX_HALF_M = 0.8  # a larger OBJECT is not a single person's chair


@dataclass(frozen=True)
class Turn:
    start_s: float
    end_s: float
    start_deg: float
    end_deg: float
    position: tuple = None

    def angle_at(self, time_s):
        if time_s <= self.start_s:
            return self.start_deg % 360.0
        if time_s >= self.end_s:
            return self.end_deg % 360.0
        t = (time_s - self.start_s) / (self.end_s - self.start_s)
        t = t * t * (3.0 - 2.0 * t)
        return (self.start_deg + shortest_turn(self.start_deg, self.end_deg) * t) % 360.0

    def turned_at(self, time_s):
        """Signed angle covered by this turn so far."""
        t = min(1.0, max(0.0, (time_s - self.start_s) / (self.end_s - self.start_s)))
        return shortest_turn(self.start_deg, self.end_deg) * t * t * (3.0 - 2.0 * t)

    def state_at(self, time_s):
        return self.position, self.angle_at(time_s)


def _lane_point(path, distances, distance):
    if distance <= 0:
        return path[0]
    if distance >= distances[-1]:
        return path[-1]
    index = bisect.bisect_right(distances, distance) - 1
    index = min(max(index, 0), len(path) - 2)
    span = distances[index + 1] - distances[index]
    ratio = 0.0 if span <= POSITION_EPSILON else (distance - distances[index]) / span
    first, second = path[index], path[index + 1]
    return (first[0] + (second[0] - first[0]) * ratio,
            first[1] + (second[1] - first[1]) * ratio)


def _lane_distance(point, path, distances):
    for index in range(len(path) - 1):
        first, second = path[index], path[index + 1]
        dx, dz = second[0] - first[0], second[1] - first[1]
        span = math.hypot(dx, dz)
        if span <= POSITION_EPSILON:
            continue
        ratio = ((point[0] - first[0]) * dx + (point[1] - first[1]) * dz) / (span * span)
        ratio = max(0.0, min(1.0, ratio))
        nearest = (first[0] + dx * ratio, first[1] + dz * ratio)
        if math.dist(nearest, point) < 1e-6:
            return distances[index] + span * ratio
    return None


def _path_distances(path):
    distances = [0.0]
    for first, second in zip(path, path[1:]):
        distances.append(distances[-1] + math.dist(first, second))
    return distances


def _crop_path(path, distances, limit):
    if limit >= distances[-1] - POSITION_EPSILON:
        return list(path), list(distances)
    for index in range(len(path) - 1):
        if distances[index + 1] >= limit - POSITION_EPSILON:
            return (list(path[:index + 1]) + [_lane_point(path, distances, limit)],
                    list(distances[:index + 1]) + [limit])
    return list(path), list(distances)


def max_move_distance(duration_s):
    """Longest distance a walk with the configured limits can cover in an interval."""
    if duration_s <= 0:
        return 0.0
    if duration_s <= 2 * MAX_SPEED_M_S / ACCELERATION_M_S2:
        return ACCELERATION_M_S2 * duration_s * duration_s / 4.0
    return MAX_SPEED_M_S * duration_s - MAX_SPEED_M_S * MAX_SPEED_M_S / ACCELERATION_M_S2


def _speed_profile(distance, duration_s):
    """Accelerate, cruise and brake over exactly distance and duration_s within the limits."""
    if distance <= POSITION_EPSILON or duration_s <= POSITION_EPSILON:
        return {"acceleration": ACCELERATION_M_S2, "peak_speed": 0.0, "accel_time": 0.0,
                "cruise_time": max(0.0, duration_s), "duration": duration_s}
    acceleration = ACCELERATION_M_S2
    discriminant = (acceleration * duration_s) ** 2 - 4.0 * acceleration * distance
    peak = (acceleration * duration_s - math.sqrt(max(0.0, discriminant))) / 2.0
    peak = max(0.0, min(MAX_SPEED_M_S, peak))
    accel_time = peak / acceleration
    return {"acceleration": acceleration, "peak_speed": peak, "accel_time": accel_time,
            "cruise_time": max(0.0, duration_s - 2.0 * accel_time), "duration": duration_s}


def _profile_distance(profile, local_s):
    if local_s <= 0:
        return 0.0
    duration = profile["duration"]
    if local_s >= duration:
        return None
    acceleration = profile["acceleration"]
    accel_time = profile["accel_time"]
    peak = profile["peak_speed"]
    if local_s < accel_time:
        return 0.5 * acceleration * local_s * local_s
    if local_s <= duration - accel_time:
        return 0.5 * acceleration * accel_time * accel_time + peak * (local_s - accel_time)
    brake = duration - local_s
    return (profile["covered"] - 0.5 * acceleration * brake * brake)


class Move:
    """One physically timed walk along a verified polyline."""

    def __init__(self, start_s, end_s, path, distances, covered, profile, entry_angle):
        self.start_s = start_s
        self.end_s = end_s
        self.path = tuple(path)
        self.distances = tuple(distances)
        self.covered = covered
        self.profile = dict(profile)
        self.profile["covered"] = covered
        self.entry_angle = entry_angle % 360.0
        self.final_angle = self.entry_angle
        self._heading_times = ()
        self._heading_angles = ()
        self._build_heading()

    @property
    def path_length(self):
        return self.distances[-1]

    def _local_distance(self, time_s):
        local = time_s - self.start_s
        if local <= 0:
            return 0.0
        if local >= self.end_s - self.start_s:
            return self.covered
        return _profile_distance(self.profile, local)

    def position_at(self, time_s):
        return _lane_point(self.path, self.distances, self._local_distance(time_s))

    def _tangent_at_distance(self, distance):
        if distance >= self.distances[-1]:
            index = len(self.path) - 2
        else:
            index = bisect.bisect_right(self.distances, distance) - 1
        index = min(max(index, 0), len(self.path) - 2)
        first, second = self.path[index], self.path[index + 1]
        dx, dz = second[0] - first[0], second[1] - first[1]
        if math.hypot(dx, dz) <= POSITION_EPSILON:
            return self.entry_angle
        return math.degrees(math.atan2(dx, dz)) % 360.0

    def _build_heading(self):
        if self.covered <= POSITION_EPSILON:
            self._heading_times, self._heading_angles = (), ()
            return
        times, angles = [self.start_s], [self.entry_angle]
        current = self.entry_angle
        time_s = self.start_s
        while time_s < self.end_s - TIME_EPSILON:
            following = min(time_s + HEADING_STEP_S, self.end_s)
            desired = self._tangent_at_distance(self._local_distance(following))
            limit = HEADING_RATE_DEG_S * (following - time_s)
            delta = max(-limit, min(limit, shortest_turn(current, desired)))
            current = (current + delta) % 360.0
            time_s = following
            times.append(time_s)
            angles.append(current)
        self._heading_times, self._heading_angles = tuple(times), tuple(angles)
        self.final_angle = current

    def angle_at(self, time_s):
        if not self._heading_times:
            return self.entry_angle
        if time_s <= self.start_s:
            return self.entry_angle
        if time_s >= self.end_s:
            return self.final_angle
        index = bisect.bisect_right(self._heading_times, time_s)
        index = min(max(index, 1), len(self._heading_times) - 1)
        before_t, after_t = self._heading_times[index - 1], self._heading_times[index]
        before_a, after_a = self._heading_angles[index - 1], self._heading_angles[index]
        span = after_t - before_t
        ratio = 0.0 if span <= TIME_EPSILON else (time_s - before_t) / span
        return (before_a + shortest_turn(before_a, after_a) * ratio) % 360.0

    def state_at(self, time_s):
        position = self.position_at(time_s)
        return (position[0], self._height, position[1]), self.angle_at(time_s)

    def attach_height(self, height):
        self._height = height

    def trajectory(self, step=TRAJECTORY_STEP_S):
        values = []
        time_s = self.start_s
        while time_s < self.end_s - TIME_EPSILON:
            position = self.position_at(time_s)
            values.append((time_s, position, self.angle_at(time_s)))
            time_s = min(time_s + step, self.end_s)
        position = self.position_at(self.end_s)
        values.append((self.end_s, position, self.angle_at(self.end_s)))
        return values


class OrientationTimeline:
    """Non-overlapping, absolute turns for one character, with immutable input."""

    def __init__(self, entity, commands):
        if not entity.is_character:
            raise ValueError("orientation timeline requires a character")
        self.entity = entity
        self.initial_deg = yaw(entity)
        self.turns = []
        current = self.initial_deg
        end = -math.inf
        for command in sorted(commands, key=lambda item: item[0]):
            start, stop, angle = command
            if not all(math.isfinite(v) for v in (start, stop, angle)):
                raise ValueError("turn values must be finite")
            if start < 0 or stop <= start or start < end:
                raise ValueError("turn intervals must be positive and non-overlapping")
            turn = Turn(start, stop, current, angle % 360.0)
            self.turns.append(turn)
            current, end = turn.end_deg, stop

    def angle_at(self, time_s):
        angle = self.initial_deg
        for turn in self.turns:
            if time_s < turn.start_s:
                break
            angle = turn.angle_at(time_s)
            if time_s < turn.end_s:
                break
        return angle

    def entity_at(self, time_s):
        return transformed_entity(self.entity, self.entity.center, self.angle_at(time_s))


def mannequin_radius(entity):
    """Radius enclosing every rendered mannequin vertex under any yaw."""
    from .render import build_mesh
    vertices = build_mesh([entity]).vertices
    return max(math.hypot(float(v[0]) - entity.center[0], float(v[2]) - entity.center[2])
               for v in vertices)


def _circle_obstacle(entity, point, radius):
    value = copy.copy(entity)
    value.center = (point[0], entity.center[1], point[1])
    value.half = (radius, entity.half[1], radius)
    value.right, value.forward = (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    return value


def _swept_obstacle(entity, start, end, radius):
    dx, dz = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dz)
    if length <= POSITION_EPSILON:
        return _circle_obstacle(entity, start, radius)
    value = copy.copy(entity)
    value.center = ((start[0] + end[0]) / 2, entity.center[1], (start[1] + end[1]) / 2)
    value.half = (radius, entity.half[1], length / 2)
    fx, fz = dx / length, dz / length
    value.forward = (fx, 0.0, fz)
    value.right = (fz, 0.0, -fx)
    return value


class CharacterTrack:
    """Ordered turns and moves of one character; gaps hold the previous state."""

    def __init__(self, entity):
        self.entity = entity
        self.initial_position = entity.center
        self.initial_deg = yaw(entity)
        self.segments = []

    def add(self, segment):
        if self.segments and segment.start_s < self.segments[-1].end_s - TIME_EPSILON:
            raise ValueError("character actions must not overlap")
        self.segments.append(segment)

    def _segment_at(self, time_s):
        found = None
        for segment in self.segments:
            if segment.start_s <= time_s + TIME_EPSILON:
                found = segment
            else:
                break
        return found

    def state_at(self, time_s):
        segment = self._segment_at(time_s)
        if segment is None:
            return self.initial_position, self.initial_deg
        return segment.state_at(min(time_s, segment.end_s))

    def entity_at(self, time_s):
        position, angle = self.state_at(time_s)
        return transformed_entity(self.entity, position, angle)

    @property
    def has_movement(self):
        return any(isinstance(segment, Move) for segment in self.segments)

    @property
    def has_turn(self):
        return any(isinstance(segment, Turn) for segment in self.segments)

    def moves(self):
        return [segment for segment in self.segments if isinstance(segment, Move)]

    def turns(self):
        return [segment for segment in self.segments if isinstance(segment, Turn)]


def _holds(item, person):
    """Is the person's centre inside this object's footprint?"""
    x, z = person.center[0] - item.center[0], person.center[2] - item.center[2]
    return (abs(x * item.right[0] + z * item.right[2]) <= item.half[0]
            and abs(x * item.forward[0] + z * item.forward[2]) <= item.half[2])


OFF_THE_FLOOR = 0.1  # a thing standing lower than this share of the body height stands on the floor
CONTACT_M = 0.03


def held_by(item, entities):
    """The person who has this loose OBJECT subject in their hands or on them in the scene pose, or None.

    Only geometry decides: the thing is within the person's body envelope, no larger than the body, off the
    floor, and nothing in the scene carries it. A thing on a table, a chair or a vehicle is never held.
    """
    if not item.is_rigid or not item.present:
        return None
    base = item.center[1] - item.half[1]
    holders = []
    for person in entities:
        if not person.is_human or not person.present or max(item.half) > person.half[1]:
            continue
        distance = math.hypot(item.center[0] - person.center[0], item.center[2] - person.center[2])
        if (abs(item.center[1] - person.center[1]) <= person.half[1]
                and base > person.center[1] - person.half[1] + 2 * person.half[1] * OFF_THE_FLOOR
                and distance <= math.hypot(person.half[0], person.half[2]) + SAFETY_GAP):
            holders.append((distance, person))
    if not holders:
        return None
    person = min(holders, key=lambda pair: pair[0])[1]
    for other in entities:
        if (other is item or other.is_human or not other.present or other.kind in ('opening', 'placeholder')
                or other.center[1] - other.half[1] >= base or other.center[1] + other.half[1] < base - CONTACT_M
                or not _holds(other, item) or _holds(other, person)):
            continue
        if held_by(other, entities) is not person:
            return None
    return person


def carrier_of(person, entities):
    """The OBJECT subject this person sits in or rides on in the scene pose, or None.

    A person can never walk into such a footprint, so the scene pose decides until they leave the seat.
    """
    carriers = [item for item in obstacles_for(person, entities)
                if item.is_rigid and _holds(item, person) and held_by(item, entities) is None]
    return min(carriers, default=None, key=lambda item: math.hypot(item.center[0] - person.center[0],
                                                                   item.center[2] - person.center[2]))


def seat_of(person, entities):
    """The carrier when it is a chair of this person alone: only such an object turns with its sitter."""
    seat = carrier_of(person, entities)
    if seat is None or max(seat.half[0], seat.half[2]) > SEAT_MAX_HALF_M:
        return None
    if any(other is not person and other.is_human and other.present and _holds(seat, other) for other in entities):
        return None
    return seat


class RideTrack(CharacterTrack):
    """A person carried by a moving OBJECT: the place on it and the angle to it stay the same."""

    def __init__(self, entity, carrier):
        super().__init__(entity)
        self.carrier = carrier
        start = carrier.entity
        offset = tuple(a - b for a, b in zip(entity.center, start.center))
        self.offset = tuple(sum(a * b for a, b in zip(offset, axis))
                            for axis in (start.right, start.up, start.forward))
        self.segments = list(carrier.segments)

    @property
    def has_movement(self):
        return self.carrier.has_movement

    @property
    def has_turn(self):
        return self.carrier.has_turn

    def state_at(self, time_s):
        item = self.carrier.entity_at(time_s)
        position = tuple(item.center[i] + sum(value * axis[i] for value, axis in
                                              zip(self.offset, (item.right, item.up, item.forward)))
                         for i in range(3))
        return position, (self.initial_deg + item.orientation_deg - self.carrier.entity.orientation_deg) % 360.0


class _RidePlan:
    """Known positions of a carried person, for others who approach or face them."""

    moves = ()

    def __init__(self, track):
        self.track = track

    def position_at(self, time_s):
        position = self.track.state_at(time_s)[0]
        return position[0], position[2]


class _PositionPlan:
    """Known horizontal positions of one character while routes are being planned."""

    def __init__(self, entity):
        self.initial = (entity.center[0], entity.center[2])
        self.moves = []

    def add(self, move):
        self.moves.append(move)
        self.moves.sort(key=lambda item: item.start_s)

    def position_at(self, time_s):
        current = self.initial
        for move in self.moves:
            if time_s <= move.start_s:
                return current
            current = move.position_at(min(time_s, move.end_s))
        return current


def _goal_point(value):
    if not isinstance(value, (list, tuple)) or len(value) not in (2, 3):
        raise ValueError("position_m must be [x, z] metres")
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item)
           for item in value):
        raise ValueError("position_m values must be finite numbers")
    return float(value[0]), float(value[1 if len(value) == 2 else 2])


class CharacterMotion:
    """Validated take timeline of turns and obstacle-aware moves."""

    def __init__(self, entities, actions, duration_s, rigid_tracks=None):
        self.skipped = []
        if not isinstance(actions, list):
            self.skipped.append('character_actions is not an array; it is ignored')
            actions = []
        self.entities = entities
        self.rigid_tracks = rigid_tracks or {}
        self.duration_s = duration_s
        self.radii = {e.key: mannequin_radius(e) for e in entities if e.is_human and e.present} if actions or self.rigid_tracks else {}
        self.timelines = {}
        self.turned_seats = {}  # OBJECT key -> key of the person whose turns carry it
        self.held = {}  # OBJECT key -> key of the person who has it in the scene pose
        for entity in entities if actions or self.rigid_tracks else ():
            person = held_by(entity, entities)
            if person is not None:
                self.held[entity.key] = person.key
        self.results = []
        by_id = {entity.key: entity for entity in entities}
        if len(by_id) != len(entities):
            raise ValueError('character_actions require unique entity IDs')
        self.by_id = by_id
        commands = self._read_commands(actions, duration_s)
        self.positions = {key: _PositionPlan(entity) for key, entity in by_id.items() if entity.is_human}
        self.rides = {}
        for entity in entities if self.rigid_tracks else ():
            carrier = carrier_of(entity, entities) if entity.is_human and entity.present else None
            if carrier is not None and carrier.key in self.rigid_tracks:
                self.rides[entity.key] = RideTrack(entity, self.rigid_tracks[carrier.key])
                self.positions[entity.key] = _RidePlan(self.rides[entity.key])
        ridden = [command for command in commands if command['char_id'] in self.rides]
        for command in ridden:
            self.skipped.append(f"character_actions[{command['index']}] for {command['char_id']!r} ignored: this person "
                                f"is carried by {self.rides[command['char_id']].carrier.entity.key!r}, which has its own movement")
        commands = [command for command in commands if command['char_id'] not in self.rides]
        self.plans = self._plan_movements(commands)
        self._build(commands)
        self.results.sort(key=lambda item: item['index'])
        self._collision_entities = None

    # --- validation --------------------------------------------------------------------------------------------------

    def _read_commands(self, actions, duration_s):
        """Read the storyboard's actions. One unusable action never invalidates the take:
        it is repaired when its meaning is clear, otherwise dropped and reported."""
        commands = []
        by_char = {}
        for index, action in enumerate(actions):
            try:
                command = self._read_command(index, action, duration_s)
            except ValueError as error:
                self.skipped.append(f'{error}; this action is ignored')
                continue
            if command is not None:
                commands.append(command)
                by_char.setdefault(command['char_id'], []).append(command)
        kept = []
        for char_id, entries in by_char.items():
            previous_end = 0.0
            for command in sorted(entries, key=lambda item: (item['start'], item['index'])):
                if command['start'] < previous_end - TIME_EPSILON:
                    # A person performs one action at a time: a simultaneous action waits for the previous one.
                    length = command['end'] - command['start']
                    start, end = previous_end, min(previous_end + length, duration_s)
                    if end - start < 0.05:
                        self.skipped.append(f"character_actions[{command['index']}] for {char_id!r} ignored: "
                                            'no time is left in the take after the preceding action')
                        continue
                    self.skipped.append(f"character_actions[{command['index']}] for {char_id!r} overlaps the preceding "
                                        f'action; it is performed at {start:g}-{end:g} s instead')
                    command['start'], command['end'] = start, end
                previous_end = command['end']
                kept.append(command)
        kept.sort(key=lambda item: item['index'])
        return kept

    def _read_command(self, index, action, duration_s):
        where = f'character_actions[{index}]'
        if not isinstance(action, dict):
            raise ValueError(f'{where} is not an object')
        char_id, kind = action.get('char_id'), action.get('action')
        entity = self.by_id.get(char_id)
        if entity is None or not entity.is_human or not entity.present:
            reason = ('unknown char_id' if entity is None else
                      'subject is not present in the take' if not entity.present else
                      'subject is scene environment, not a character')
            raise ValueError(f'{where} for {char_id!r}: {reason}')
        start, end = action.get('start_s'), action.get('end_s')
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in (start, end)):
            raise ValueError(f'{where}: start_s and end_s must be numbers')
        # Times outside the take are brought back inside it.
        start, end = max(0.0, float(start)), min(float(end), float(duration_s))
        if end <= start:
            raise ValueError(f'{where}: its time interval lies outside the take')
        command = {'index': index, 'action': action, 'char_id': char_id, 'kind': kind,
                   'start': start, 'end': end, 'target_id': None,
                   'angle': None, 'goal': None, 'distance': None}
        if kind == 'turn':
            angle = action.get('angle_deg')
            if isinstance(angle, bool) or not isinstance(angle, (int, float)) or not math.isfinite(angle):
                raise ValueError(f'{where}: angle_deg must be finite')
            command['angle'] = float(angle) % 360.0
        elif kind == 'face_target':
            target = self.by_id.get(action.get('target_id'))
            if target is None or not target.present or target is entity:
                raise ValueError(f'{where}: target is missing, absent or self')
            command['target_id'] = target.key
        elif kind == 'move_to':
            try:
                command['goal'] = _goal_point(action.get('position_m'))
            except ValueError as error:
                raise ValueError(f'{where}: {error}') from None
        elif kind == 'approach':
            target = self.by_id.get(action.get('target_id'))
            if target is None or not target.present or target is entity:
                raise ValueError(f'{where}: target is missing, absent or self')
            distance = action.get('distance_m')
            if (isinstance(distance, bool) or not isinstance(distance, (int, float))
                    or not math.isfinite(distance) or distance < 0):
                raise ValueError(f'{where}: distance_m must be a nonnegative finite number')
            command['target_id'] = target.key
            command['distance'] = float(distance)
        else:
            raise ValueError(f'{where}: unsupported action {kind!r}')
        return command

    # --- route planning ----------------------------------------------------------------------------------------------

    def _dynamic_obstacles(self, entity, start_s, end_s, positions):
        obstacles = []
        for other in self.entities:
            if other is entity or not other.is_human or not other.present:
                continue
            radius = self.radii[other.key]
            plan = positions[other.key]
            overlaps = [move for move in plan.moves
                        if move.start_s < end_s - TIME_EPSILON and move.end_s > start_s + TIME_EPSILON]
            if overlaps:
                for move in overlaps:
                    first = max(start_s, move.start_s)
                    last = min(end_s, move.end_s)
                    if last - first <= TIME_EPSILON:
                        continue
                    sub = self._subpath(move, first, last)
                    for point in sub:
                        obstacles.append(_circle_obstacle(other, point, radius))
                    for a, b in zip(sub, sub[1:]):
                        obstacles.append(_swept_obstacle(other, a, b, radius))
            else:
                obstacles.append(_circle_obstacle(other, plan.position_at(start_s), radius))
        return obstacles

    @staticmethod
    def _time_at_distance(move, distance):
        if distance <= 0:
            return move.start_s
        if distance >= move.covered:
            return move.end_s
        profile = move.profile
        acceleration = profile['acceleration']
        accel_time = profile['accel_time']
        peak = profile['peak_speed']
        accel_distance = 0.5 * acceleration * accel_time * accel_time
        if distance <= accel_distance:
            return move.start_s + math.sqrt(2.0 * distance / acceleration)
        cruise_distance = peak * profile['cruise_time']
        if distance <= accel_distance + cruise_distance:
            return move.start_s + accel_time + (distance - accel_distance) / peak
        brake = math.sqrt(2.0 * (move.covered - distance) / acceleration)
        return move.end_s - brake

    def _subpath(self, move, start_s, end_s):
        first = move.position_at(start_s)
        last = move.position_at(end_s)
        low = _lane_distance(first, move.path, move.distances)
        high = _lane_distance(last, move.path, move.distances)
        low = 0.0 if low is None else low
        high = move.covered if high is None else high
        points = [first]
        for vertex, distance in zip(move.path[1:-1], move.distances[1:-1]):
            if low + POSITION_EPSILON < distance < high - POSITION_EPSILON:
                points.append(vertex)
        points.append(last)
        return points

    def _movement_obstacles(self, entity, start_s, end_s, positions):
        static = [other for other in obstacles_for(entity, self.entities)
                  if not other.is_human and other.key not in self.rigid_tracks and other.key not in self.held]
        for track in self.rigid_tracks.values():
            if self.held.get(track.entity.key) == entity.key:
                continue
            times = [start_s, end_s] + [key[0] for key in track.keys if start_s < key[0] < end_s]
            times = sorted(set(times))
            radius = math.sqrt(sum(value * value for value in track.entity.half))
            for first, last in zip(times, times[1:]):
                a, b = track.entity_at(first).center, track.entity_at(last).center
                if max(a[1], b[1]) + radius <= entity.center[1] - entity.half[1] or min(a[1], b[1]) - radius >= entity.center[1] + entity.half[1]:
                    continue
                obstacle = copy.copy(track.entity)
                obstacle.center = tuple((a[i] + b[i]) / 2 for i in range(3))
                obstacle.half = tuple(abs(a[i] - b[i]) / 2 + radius for i in range(3))
                obstacle.right, obstacle.up, obstacle.forward = (1, 0, 0), (0, 1, 0), (0, 0, 1)
                static.append(obstacle)
        return static + self._dynamic_obstacles(entity, start_s, end_s, positions)

    def _own_seat(self, entity, start_s):
        """The chair this person still sits in at the given time; None once they have walked away."""
        if any(move.start_s < start_s - TIME_EPSILON for move in self.positions[entity.key].moves):
            return None
        return seat_of(entity, self.entities)

    @staticmethod
    def _path_from_seat(entity, seat, entry, goal, obstacles, radius, gap):
        """Slide straight out of the chair, then walk around it like any other obstacle.

        Returns (path, goal_adjusted) or None. The way the person faces is preferred.
        """
        others = [item for item in obstacles if item.key != seat.key]
        if _holds(seat, transformed_entity(entity, (goal[0], entity.center[1], goal[1]), 0.0)):
            return None
        exits = []
        for offset in (0, 45, -45, 90, -90, 135, -135, 180):
            angle = math.radians(yaw(entity) + offset)
            for step in range(1, 51):
                point = (entry[0] + math.sin(angle) * step * 0.05, entry[1] + math.cos(angle) * step * 0.05)
                if segment_clear(point, point, [seat], radius, gap):
                    if segment_clear(entry, point, others, radius, gap):
                        cost = step * 0.05 + math.hypot(goal[0] - point[0], goal[1] - point[1]) + abs(offset) / 180.0
                        exits.append((cost, abs(offset), offset, point))
                    break
        exits.sort()
        for finder, adjusted in ((find_path, False), (nearest_reachable, True)):
            for _, _, _, point in exits:
                tail = finder(point, goal, obstacles, radius, gap=gap)
                if tail is not None:
                    return [entry, *(p for p in tail if p != entry)], adjusted
        return None

    def _plan_movements(self, commands):
        plans = {}
        ordered = [command for command in commands if command['kind'] in ('move_to', 'approach')]
        # Fixed goals first so an approach can see a target's already planned movement at any
        # time. Approaches then avoid every fixed corridor over their overlapping intervals.
        ordered.sort(key=lambda item: (item['kind'] == 'approach', item['start'], item['index']))
        for command in ordered:
            entity = self.by_id[command['char_id']]
            start, end = command['start'], command['end']
            entry = self.positions[entity.key].position_at(start)
            radius = self.radii[entity.key]
            plan = {'status': 'blocked', 'reason': None, 'entry': entry, 'goal': None,
                    'path': [], 'path_length': 0.0, 'covered': 0.0, 'goal_adjusted': False,
                    'move': None, 'peak_speed': 0.0, 'acceleration': ACCELERATION_M_S2,
                    'gap': SAFETY_GAP}
            if command['kind'] == 'approach':
                target = self.by_id[command['target_id']]
                if target.is_human:
                    target_position = self.positions[target.key].position_at(end)
                elif target.key in self.rigid_tracks:
                    target_center = self.rigid_tracks[target.key].entity_at(end).center
                    target_position = (target_center[0], target_center[2])
                else:
                    target_position = (target.center[0], target.center[2])
                dx, dz = entry[0] - target_position[0], entry[1] - target_position[1]
                run = math.hypot(dx, dz)
                if run <= POSITION_EPSILON:
                    dx, dz, run = 0.0, 1.0, 1.0
                plan['goal'] = (target_position[0] + dx / run * command['distance'],
                                target_position[1] + dz / run * command['distance'])
                if run <= command['distance'] + POSITION_EPSILON:
                    plan['goal'] = entry
            else:
                plan['goal'] = command['goal']
            obstacles = self._movement_obstacles(entity, start, end, self.positions)
            seat = self._own_seat(entity, start)
            if seat is not None and seat.key in self.rigid_tracks:
                seat = None
            gap = SAFETY_GAP
            path = None
            if seat is not None:
                for gap in (SAFETY_GAP, 0.0):
                    found = self._path_from_seat(entity, seat, entry, plan['goal'], obstacles, radius, gap)
                    if found is not None:
                        path, plan['goal_adjusted'] = found
                        if plan['goal_adjusted']:
                            plan['reason'] = 'goal is unreachable; nearest reachable position is used'
                        break
            else:
                path = find_path(entry, plan['goal'], obstacles, radius)
            if seat is None and path is None and not segment_clear(entry, entry, obstacles, radius) and \
                    segment_clear(entry, entry, obstacles, radius, gap=0.0):
                path = find_path(entry, plan['goal'], obstacles, radius, gap=0.0)
                gap = 0.0
                if path is not None:
                    plan['reason'] = 'the start is inside the 0.05 m safety margin; actual mannequin clearance is used'
            if seat is None and path is None:
                path = nearest_reachable(entry, plan['goal'], obstacles, radius, gap=gap)
                if path is not None:
                    plan['goal_adjusted'] = True
                    plan['reason'] = 'goal is unreachable; nearest reachable position is used'
            if path is None:
                plan['reason'] = 'no collision-free route to the target'
                plans[command['index']] = plan
                continue
            plan['gap'] = gap
            for number, (a, b) in enumerate(zip(path, path[1:])):
                blockers = obstacles if seat is None or number else [item for item in obstacles if item.key != seat.key]
                if not segment_clear(a, b, blockers, radius, gap):
                    plan['reason'] = 'route failed continuous clearance verification'
                    plans[command['index']] = plan
                    path = None
                    break
            if path is None:
                continue
            distances = _path_distances(path)
            length = distances[-1]
            plan['path'] = path
            plan['path_length'] = length
            if length <= POSITION_EPSILON:
                plan['status'] = 'completed'
                plan['reason'] = None
                plans[command['index']] = plan
                continue
            reach = max_move_distance(end - start)
            covered = min(length, reach)
            if covered <= POSITION_EPSILON:
                plan['reason'] = 'time interval is too short for a physically plausible step'
                plans[command['index']] = plan
                continue
            if covered < length - POSITION_EPSILON:
                plan['status'] = 'shortened'
                plan['reason'] = (f'the goal needs {length:.2f} m in {end - start:.2f} s; '
                                  f'the character walks {covered:.2f} m at a plausible speed')
            else:
                plan['status'] = 'adjusted' if plan['goal_adjusted'] else 'completed'
            cropped, cropped_distances = _crop_path(path, distances, covered)
            profile = _speed_profile(covered, end - start)
            move = Move(start, end, cropped, cropped_distances, covered, profile, yaw(entity))
            move.attach_height(entity.center[1])
            plan['move'] = move
            plan['covered'] = covered
            plan['peak_speed'] = profile['peak_speed']
            self.positions[entity.key].add(move)
            plans[command['index']] = plan
        return plans

    # --- timeline ----------------------------------------------------------------------------------------------------

    def _turn_clear(self, entity, start_s, end_s):
        position = self.positions[entity.key].position_at(start_s)
        seat = self._own_seat(entity, start_s)
        obstacles = [item for item in self._movement_obstacles(entity, start_s, end_s, self.positions)
                     if seat is None or item.key != seat.key]
        return segment_clear(position, position, obstacles, self.radii[entity.key], gap=0.0)

    def _target_angle(self, command, position):
        target = self.by_id[command['target_id']]
        if target.is_human:
            target_position = self.positions[target.key].position_at(command['end'])
        elif target.key in self.rigid_tracks:
            target_center = self.rigid_tracks[target.key].entity_at(command['end']).center
            target_position = (target_center[0], target_center[2])
        else:
            target_position = (target.center[0], target.center[2])
        dx, dz = target_position[0] - position[0], target_position[1] - position[2]
        if math.hypot(dx, dz) < POSITION_EPSILON:
            raise ValueError("cannot face a target at the same horizontal position")
        return math.degrees(math.atan2(dx, dz)) % 360.0

    def _build(self, commands):
        tracks = {entity.key: CharacterTrack(entity) for entity in self.entities if entity.is_human}
        results = []
        ordered = sorted(commands, key=lambda item: (item['start'], item['index']))
        for command in ordered:
            entity = self.by_id[command['char_id']]
            track = tracks[entity.key]
            start, end = command['start'], command['end']
            initial_position, initial_angle = track.state_at(start)
            result = {'index': command['index'], 'requested': dict(command['action']),
                      'action': command['kind'], 'status': 'blocked', 'reason': None,
                      'char_id': command['char_id'], 'start_s': start, 'end_s': end,
                      'initial_position_m': list(initial_position),
                      'final_position_m': list(initial_position),
                      'initial_orientation_deg': initial_angle,
                      'final_orientation_deg': initial_angle,
                      'interpolation': 'smoothstep_shortest_arc'}
            if command['kind'] in ('turn', 'face_target'):
                try:
                    angle = command['angle'] if command['kind'] == 'turn' else self._target_angle(command, initial_position)
                except ValueError as error:
                    result['reason'] = str(error)
                    results.append(result)
                    continue
                clear = self._turn_clear(entity, start, end) or abs(shortest_turn(initial_angle, angle)) < 1e-9
                if clear:
                    turn = Turn(start, end, initial_angle, angle, initial_position)
                    track.add(turn)
                    seat = self._own_seat(entity, start)
                    if seat is not None:
                        self.turned_seats[seat.key] = entity.key
                    final_position, final_angle = turn.state_at(end)
                    result.update(status='completed', final_position_m=list(final_position),
                                  final_orientation_deg=final_angle)
                else:
                    result['reason'] = 'rotation safety envelope intersects an obstacle'
                results.append(result)
                continue
            plan = self.plans[command['index']]
            result['goal_position_m'] = [*plan['goal'], entity.center[1]] if plan['goal'] else None
            result['goal_adjusted'] = bool(plan['goal_adjusted'])
            result['path_length_m'] = round(plan['path_length'], 4)
            result['covered_distance_m'] = round(plan['covered'], 4)
            result['peak_speed_m_s'] = round(plan['peak_speed'], 4)
            result['acceleration_m_s2'] = plan['acceleration']
            result['clearance_gap_m'] = plan['gap']
            move = plan['move']
            result['path_m'] = [list(point) for point in (move.path if move is not None else plan['path'])]
            if move is not None:
                move.entry_angle = initial_angle
                move._build_heading()
                track.add(move)
                final_position, final_angle = track.state_at(end)
                trajectory = []
                for time_s, position, angle in move.trajectory():
                    trajectory.append({'time_s': round(time_s, 4),
                                       'position_m': [round(position[0], 4), round(entity.center[1], 4),
                                                      round(position[1], 4)],
                                       'orientation_deg': round(angle, 4)})
                result['trajectory_m'] = trajectory
                if plan['status'] == 'blocked':
                    plan['status'] = 'completed'
                    plan['reason'] = None
                result.update(status=plan['status'], reason=plan['reason'],
                              final_position_m=[round(value, 4) for value in final_position],
                              final_orientation_deg=final_angle)
            elif plan['status'] == 'completed':
                result.update(status='completed', reason=None)
            else:
                result['reason'] = plan['reason']
            results.append(result)
        self.timelines = {**tracks, **self.rides}
        self.results = results

    def carried_objects(self):
        """OBJECT key -> timeline of its holder, for held things that travel or turn with the person."""
        return {key: self.timelines[person] for key, person in self.held.items()
                if key not in self.rigid_tracks and (self.timelines[person].has_movement or self.timelines[person].has_turn)}

    # --- per-frame state ---------------------------------------------------------------------------------------------

    def entities_at(self, time_s):
        from .ray_engine import active_ray_session
        session = active_ray_session()
        if session is not None and session.mode != 'legacy':
            return session.motion_entities(self, time_s)
        return self.entities_at_uncached(time_s)

    def entities_at_uncached(self, time_s):
        return [self.timelines[e.key].entity_at(time_s) if e.key in self.timelines else e
                for e in self.entities]

    def signature_at(self, time_s):
        values = []
        for key in sorted(self.timelines):
            position, angle = self.timelines[key].state_at(time_s)
            values.append((key, round(angle, 6), round(position[0], 6), round(position[2], 6)))
        return tuple(values)

    def collision_entities(self):
        """Scene geometry and stationary character envelopes for camera placement.

        Moving characters are not represented by their whole swept corridor here: that
        would forbid an over-the-shoulder camera behind a walking foreground. They are
        checked at their actual pose over time by camera_path_clear instead.
        """
        if self._collision_entities is not None:
            return self._collision_entities
        result = []
        for entity in self.entities:
            track = self.timelines.get(entity.key)
            if track is None:
                result.append(entity)
                continue
            if track.has_movement:
                continue
            if track.has_turn:
                value = copy.copy(entity)
                radius = self.radii[entity.key]
                value.half = (radius, entity.half[1], radius)
                value.right, value.forward = (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
                result.append(value)
            else:
                result.append(entity)
        self._collision_entities = result
        return result

    @staticmethod
    def _inside_box(point, entity, margin=0.0):
        offset = (point[0] - entity.center[0], point[1] - entity.center[1],
                  point[2] - entity.center[2])
        local_x = offset[0] * entity.right[0] + offset[2] * entity.right[2]
        local_z = offset[0] * entity.forward[0] + offset[2] * entity.forward[2]
        return (abs(local_x) < entity.half[0] + margin and abs(offset[1]) < entity.half[1] + margin
                and abs(local_z) < entity.half[2] + margin)

    @staticmethod
    def _segment_hits_box(start, end, entity):
        direction = (end[0] - start[0], end[1] - start[1], end[2] - start[2])
        offset = (start[0] - entity.center[0], start[1] - entity.center[1],
                  start[2] - entity.center[2])
        local_start = (offset[0] * entity.right[0] + offset[2] * entity.right[2], offset[1],
                       offset[0] * entity.forward[0] + offset[2] * entity.forward[2])
        local_direction = (direction[0] * entity.right[0] + direction[2] * entity.right[2],
                           direction[1],
                           direction[0] * entity.forward[0] + direction[2] * entity.forward[2])
        enter, leave = -math.inf, math.inf
        for axis in range(3):
            half = entity.half[axis]
            step = local_direction[axis]
            origin = local_start[axis]
            if abs(step) < POSITION_EPSILON:
                if origin < -half or origin > half:
                    return False
                continue
            low = (-half - origin) / step
            high = (half - origin) / step
            if low > high:
                low, high = high, low
            enter, leave = max(enter, low), min(leave, high)
            if enter > leave:
                return False
        return leave >= 0.0 and enter <= 1.0

    def camera_clear(self, position, time_s, margin=0.02):
        """True when the camera point is outside every character's actual mannequin box."""
        for entity in self.entities_at(time_s):
            if entity.is_human and entity.present and self._inside_box(position, entity, margin):
                return False
        return True

    def camera_path_clear(self, samples, margin=0.02):
        """Check camera samples and every segment between them against moving characters.

        Each pair of samples sweeps the character's rendered radius over the interval, so a
        thin gap between two rendered frames cannot hide a crossing.
        """
        for time_s, position in samples:
            if not self.camera_clear(position, time_s, margin):
                return False
        cache = {}
        def state_at(time_s, key):
            stamp = round(time_s, 9)
            if (stamp, key) not in cache:
                entity = next(e for e in self.entities_at(time_s) if e.key == key)
                cache[(stamp, key)] = entity
            return cache[(stamp, key)]
        for (first_t, first_p), (second_t, second_p) in zip(samples, samples[1:]):
            if second_t - first_t <= TIME_EPSILON:
                continue
            for key, track in self.timelines.items():
                if not track.has_movement and not track.has_turn:
                    continue
                first = state_at(first_t, key)
                second = state_at(second_t, key)
                radius = self.radii[key]
                swept = _swept_obstacle(first, (first.center[0], first.center[2]),
                                        (second.center[0], second.center[2]), radius)
                if self._segment_hits_box(first_p, second_p, swept):
                    return False
        return True

