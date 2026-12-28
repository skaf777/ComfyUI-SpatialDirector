"""Wide Dolly Zoom: pull the resolved camera back and widen its lens until the cast is in frame.

The module runs last, on resolved world keyframes, so every output reads the same camera. The view axis and
the look-at points stay as they were: only the camera position and fov_y_deg change. Collision, face and
occlusion checks are the ones Smart Camera Placement already uses.
"""

import math

from .camera import DEFAULT_ASPECT, Camera, CameraShot, Keyframe
from .projection import (NEAR_CLIP, WORLD_UP, CameraPose, ProjectionProfile, _add, _corners, _face_visible,
                         _length, _metric_positions_clear, _occlusion, _point_in_box, _ray_box, _sample_times, _scale,
                         _shot_times, _sub, _to_camera, _Track, face_landmarks, interpolate, project_entity)

# The lens is a plain pinhole here, because DEBUG_DATA carries only position, look-at and fov_y_deg.
FOV_MAX = 100.0       # widest lens used to bring a character into frame
FOV_COMFORT = 75.0    # pull back further rather than go wider than this
FOV_FLOOR = 60.0      # the full setting is never narrower than this
WIDE_PROJECTION = ProjectionProfile(120.0, 1.0, 0.0)

PULL_LIMIT_M = 4.0    # reach in a room; large open scenes scale it with the shot distance
PULL_STEPS = 16
RISE_ANGLES = (0.0, 15.0, 30.0)
SIDE_MARGIN_M = 0.25
HEIGHT_MARGIN_M = 0.25
GROUND_CLEARANCE_M = 0.05
COVER_STEP = 0.1      # smaller differences in the covered share of the frame do not matter
FOREGROUND_DEPTH = 0.7  # share of the look-at distance that counts as foreground
FRAME_FILL = 0.94     # share of the half-frame a character's box may reach


def _amount(value):
    return max(0.0, min(1.0, float(value or 0.0) / 100.0))


def _directions(keyframes, rise_deg, constant):
    """Unit pull-back vector of every keyframe: away from the look-at point, optionally raised."""
    result = []
    for key in keyframes:
        back = _sub(key.position_m, key.look_at_m)
        back = _scale(back, 1 / _length(back))
        if rise_deg:
            angle = math.radians(rise_deg)
            back = _add(_scale(back, math.cos(angle)), _scale(WORLD_UP, math.sin(angle)))
            back = _scale(back, 1 / _length(back))
        result.append(back)
    return [result[0]] * len(result) if constant else result


def _moved(keyframes, directions, pull, tangent=None, amount=1.0):
    """Keyframes pulled back by `pull` metres; the lens goes `amount` of the way to `tangent`."""
    result = []
    for key, direction in zip(keyframes, directions):
        fov = key.fov_y_deg
        if tangent is not None:
            own = math.tan(math.radians(fov) / 2)
            fov = round(math.degrees(2 * math.atan(own + max(0.0, tangent - own) * amount)), 2)
        position = (tuple(round(value, 4) for value in _add(key.position_m, _scale(direction, pull)))
                    if pull else key.position_m)
        result.append(Keyframe(key.time_s, position, key.look_at_m, fov))
    return result


class _Shot:
    """What does not change between the candidates of one shot."""

    def __init__(self, shot, record, entities, motion, duration_s, scene_type):
        self.shot = shot
        self.keyframes = shot.keyframes
        self.motion = motion
        self.entities = entities
        # Collisions are checked along the whole path, framing on evenly sampled frames.
        times = _shot_times(shot, duration_s)
        self.path_times = sorted(set(times + [key.time_s for key in shot.keyframes
                                              if times and times[0] <= key.time_s <= times[-1]]))
        self.times = _sample_times(times)
        self.collision = motion.collision_entities() if motion else entities
        self.solids = [entity for entity in self.collision if entity.kind not in ("opening", "placeholder")]
        self.staging = [list(motion.entities_at(time)) if motion else entities for time in self.times]
        # Automatic motion starts from one static pose: moving the whole path by one vector keeps its
        # displacement while its angular swing around the subject shrinks with the distance.
        self.constant = bool(record.get("cinematic_motion"))
        self.ground = scene_type != "SPACE"
        track = _Track(self.keyframes)
        self.poses = [CameraPose(*interpolate(track, time), calibrated=False) for time in self.times]
        self.subject = self._subject(record)
        self.open_faces = [self._face_open(pose, staging) for pose, staging in zip(self.poses, self.staging)]

    def _subject(self, record):
        for key in ((self.shot.subject or {}).get("char_id"), record.get("target_id")):
            if any(entity.key == key for entity in self.staging[0]):
                return key
        best = None
        for entity in self.staging[0]:
            if not entity.is_character or not entity.present:
                continue
            view = project_entity(self.poses[0], entity, DEFAULT_ASPECT)
            if view["visible"]:
                offset = abs(view["center_x"] - 0.5)
                if best is None or offset < best[0]:
                    best = (offset, entity.key)
        return best[1] if best else None

    def _face_open(self, pose, staging):
        entity = next((item for item in staging if item.key == self.subject), None)
        if entity is None or not entity.present:
            return False
        if entity.is_human:
            return _face_visible(pose.position, face_landmarks(entity), staging, entity.key)
        hidden = _occlusion(pose, entity, DEFAULT_ASPECT, staging)
        return hidden["samples"] > 0 and not hidden["fully_occluded"]

    def _roomy(self, keyframes):
        """The camera keeps a small distance to solids and stays above the ground."""
        before, after = _Track(self.keyframes), _Track(keyframes)
        for time in self.path_times:
            old, new = interpolate(before, time)[0], interpolate(after, time)[0]
            if self.ground and new[1] < min(GROUND_CLEARANCE_M, old[1]):
                return False
            for entity in self.solids:
                if self._near(new, entity) and not self._near(old, entity):
                    return False
        return True

    @staticmethod
    def _near(point, entity):
        class Grown:
            center, right, up, forward = entity.center, entity.right, entity.up, entity.forward
            half = (entity.half[0] + SIDE_MARGIN_M, entity.half[1] + HEIGHT_MARGIN_M,
                    entity.half[2] + SIDE_MARGIN_M)
        return _point_in_box(point, Grown)

    def valid(self, keyframes):
        if not self._roomy(keyframes):
            return False
        if not _metric_positions_clear(keyframes, self.path_times, self.collision, self.motion):
            return False
        track = _Track(keyframes)
        for time, staging, was_open in zip(self.times, self.staging, self.open_faces):
            if was_open and not self._face_open(CameraPose(*interpolate(track, time), calibrated=False), staging):
                return False
        return True

    def needed(self, keyframes):
        """{character: half-angle tangent that keeps its box in frame at every sampled time}."""
        track = _Track(keyframes)
        needed = {}
        for time, staging in zip(self.times, self.staging):
            position, target, _ = interpolate(track, time)
            pose = CameraPose(position, target, FOV_MAX, calibrated=False)
            for entity in staging:
                if not entity.is_human or not entity.present:
                    continue
                value = 0.0
                for corner in _corners(entity):
                    x, y, depth = _to_camera(pose, corner)
                    if depth <= NEAR_CLIP:
                        value = math.inf
                        break
                    value = max(value, abs(x) / DEFAULT_ASPECT / depth, abs(y) / depth)
                value /= FRAME_FILL
                if value <= pose.tan_half and _occlusion(pose, entity, DEFAULT_ASPECT, staging)["fully_occluded"]:
                    value = math.inf
                needed[entity.key] = max(needed.get(entity.key, 0.0), value)
        return needed

    def foreground(self, keyframes, tangent):
        """Share of the frame taken by solids standing between the camera and the look-at distance.

        A railing or a person the camera moved behind counts; the ground and anything below the subject does not.
        """
        from .render import occlusion_mode
        track = _Track(keyframes)
        covered = total = 0
        for index in {0, len(self.times) - 1}:
            time, staging = self.times[index], self.staging[index]
            pose = CameraPose(*interpolate(track, time), calibrated=False)
            reach = _length(_sub(pose.target, pose.position)) * FOREGROUND_DEPTH
            subject = next((item for item in staging if item.key == self.subject), None)
            base = subject.center[1] - subject.half[1] if subject else -math.inf
            solids = [entity for entity in staging if entity.present is not False
                      and entity.kind not in ("opening", "placeholder")
                      and (entity.is_character or occlusion_mode(entity.occlusion_geometry) in ("solid", "components"))
                      and entity.center[1] + entity.half[1] > base]
            for row in range(9):
                for column in range(16):
                    x = ((column + 0.5) / 8 - 1) * tangent * DEFAULT_ASPECT
                    y = (1 - (row + 0.5) / 4.5) * tangent
                    ray = _scale(_add(pose.forward, _add(_scale(pose.right, x), _scale(pose.up, y))), reach)
                    total += 1
                    covered += any(hit is not None and hit < 1.0
                                   for hit in (_ray_box(pose.position, ray, entity) for entity in solids))
        return covered / total


def _tangent(fov_deg):
    return math.tan(math.radians(fov_deg) / 2)


def _solve(context, reach):
    """(directions, pull, tangent, valid pulls, characters framed, characters present) of the full setting."""
    limit, comfort, floor = _tangent(FOV_MAX), _tangent(FOV_COMFORT), _tangent(FOV_FLOOR)
    candidates = []
    for rise in RISE_ANGLES:
        directions = _directions(context.keyframes, rise, context.constant)
        pulls = []
        for step in range(PULL_STEPS + 1):
            pull = reach * step / PULL_STEPS
            if step == 0 and rise:
                continue
            keyframes = _moved(context.keyframes, directions, pull)
            if step and not context.valid(keyframes):
                continue
            pulls.append(pull)
            needed = context.needed(keyframes)
            framed = [value for value in needed.values() if value <= limit]
            candidates.append((len(framed), len(needed), max([floor, *framed]), rise, pull, directions, pulls, keyframes))
    most = max(candidate[0] for candidate in candidates)
    best = None
    for framed, present, tangent, rise, pull, directions, pulls, keyframes in candidates:
        if framed < most:
            continue
        # The least covered frame first, then an undistorted lens, the level axis and the shorter move.
        cover = context.foreground(keyframes, tangent)
        score = (round(cover / COVER_STEP), max(tangent, comfort), rise, pull)
        if best is None or score < best[0]:
            best = (score, directions, pull, tangent, pulls, framed, present)
    return best[1:]


def apply_wide_dolly(camera, entities, duration_s, motion=None, amount=100, scene_type="INTERIOR"):
    """Return a Camera whose shots are pulled back and widened by 0-100 % of the full setting."""
    share = _amount(amount)
    if share <= 0:
        return camera
    notes = list(camera.notes)
    placements = dict(camera.placement)
    shots = []
    for shot in camera.shots:
        if (shot.mode not in ("metric", "subject_relative", "ots") or not _shot_times(shot, duration_s)
                or any(_length(_sub(key.position_m, key.look_at_m)) <= NEAR_CLIP for key in shot.keyframes)):
            shots.append(shot)
            continue
        record = dict(placements.get(shot.shot_id) or {})
        context = _Shot(shot, record, entities, motion, duration_s, scene_type)
        distance = max(_length(_sub(key.position_m, key.look_at_m)) for key in shot.keyframes)
        directions, full_pull, tangent, pulls, framed, present = _solve(context, max(PULL_LIMIT_M, 2 * distance))
        # A partial setting stops at the nearest checked position that is not further than its share.
        pull = full_pull * share
        if share < 1 and pull and not context.valid(_moved(shot.keyframes, directions, pull)):
            pull = max((value for value in pulls if value <= pull), default=0.0)
        keyframes = _moved(shot.keyframes, directions, pull, tangent, share)
        old_fov, new_fov = shot.keyframes[0].fov_y_deg, keyframes[0].fov_y_deg
        record["wide_dolly"] = {"amount": round(share * 100, 2), "pull_m": round(pull, 3),
                                "fov_y_deg": [old_fov, new_fov], "framed_at_full": framed, "characters": present}
        placements[shot.shot_id] = record
        shots.append(CameraShot(shot.shot_id, shot.start_s, shot.end_s, shot.mode, keyframes,
                                shot.subject, shot.document))
        notes.append(f"{shot.shot_id}: wide dolly zoom {share * 100:g}%: camera moved {pull:.2f} m, "
                     f"vertical fov {old_fov:.1f} -> {new_fov:.1f} deg; "
                     f"the full setting keeps {framed} of {present} characters in frame for the whole shot.")
    return Camera(camera.document, camera.schema, camera.duration_s, camera.aspect, camera.aspect_text,
                  shots, notes, placements)
