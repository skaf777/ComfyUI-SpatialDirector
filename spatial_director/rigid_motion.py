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


class CombinedMotion:
    def __init__(self, entities, actions, raw_tracks, duration):
        from .character_motion import CharacterMotion
        if not isinstance(raw_tracks, list):
            raise ValueError("object_tracks must be an array")
        self.entities = entities
        self.rigid = {}
        by_id = {entity.key: entity for entity in self.entities}
        for raw in raw_tracks:
            if not isinstance(raw, dict):
                raise ValueError("object_tracks entry must be an object")
            key = raw.get("char_id")
            entity = by_id.get(key)
            if entity is None or not entity.is_rigid or not entity.present or key in self.rigid:
                raise ValueError(f"object_tracks has unknown, duplicate, absent or non-OBJECT char_id {key!r}")
            self.rigid[key] = RigidTrack(entity, raw, duration)
        self.human = CharacterMotion(entities, actions, duration, rigid_tracks=self.rigid)
        self.results = self.human.results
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
                    c0, c1 = track.entity_at(a).center, track.entity_at(b).center
                    start = tuple(camera_a[i]-c0[i] for i in range(3))
                    delta = tuple((camera_b[i]-c1[i])-start[i] for i in range(3))
                    length = sum(x*x for x in delta)
                    f = max(0.0, min(1.0, -sum(start[i]*delta[i] for i in range(3))/length)) if length else 0.0
                    distance = math.sqrt(sum((start[i]+f*delta[i])**2 for i in range(3)))
                    radius = math.sqrt(sum(x*x for x in track.entity.half)) + margin
                    if distance < radius:
                        return False
        return True
