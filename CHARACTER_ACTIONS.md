# Character actions: turns, facing and movement

The optional top-level `character_actions` array in `[CAMERA JSON]` contains take-relative actions. Every action
uses absolute seconds inside the take and one present character as `char_id`.

```json
"character_actions": [
  {"char_id": "tair",  "action": "turn",        "angle_deg": 270, "start_s": 0.0, "end_s": 1.2},
  {"char_id": "chara", "action": "face_target", "target_id": "tair", "start_s": 1.5, "end_s": 2.2},
  {"char_id": "niza",  "action": "move_to",     "position_m": [1.04, 1.2], "start_s": 2.0, "end_s": 5.0},
  {"char_id": "irma",  "action": "approach",    "target_id": "niza", "distance_m": 0.9, "start_s": 5.0, "end_s": 7.0}
]
```

## Commands

| Action | Required fields | Meaning |
| --- | --- | --- |
| `turn` | `angle_deg` | Turn in place to an absolute world yaw. 0 is +Z, 90 is +X, 180 is -Z, 270 is -X. |
| `face_target` | `target_id` | Turn in place to face another present entity. |
| `move_to` | `position_m` | Walk to horizontal coordinates `[x, z]` in metres. `[x, y, z]` is accepted and `y` is ignored. |
| `approach` | `target_id`, `distance_m` | Walk to a point `distance_m` metres from the target, on the line from the target through the character's current position. If the character is already closer than `distance_m`, it stays in place. |

### Field contract

| Field | Type | Required | Rules |
| --- | --- | --- | --- |
| `char_id` | string | yes | Key of a present character in `SCENE_JSON`. |
| `action` | string | yes | `turn`, `face_target`, `move_to` or `approach`. |
| `start_s` | number | yes | Finite; `0 <= start_s`. |
| `end_s` | number | yes | Finite; `end_s > start_s`; `end_s <= duration_s`. |
| `angle_deg` | number | for `turn` | Finite absolute world yaw; normalized modulo 360. |
| `target_id` | string | for `face_target`, `approach` | Present entity; not the acting character. A character or a scene object. |
| `position_m` | array | for `move_to` | Exactly 2 or 3 finite numbers. `[x, z]` or `[x, y, z]`; `y` is ignored. |
| `distance_m` | number | for `approach` | Finite; `distance_m >= 0`. |

Unknown extra fields are ignored. The four fields `char_id`, `action`, `start_s` and `end_s` are always
required. Intervals of one character cannot overlap; intervals of different characters may overlap and are
resolved together.

`angle_deg` is an absolute world yaw and is normalized modulo 360. `face_target` computes the yaw from the
character's actual position at the turn's start and the target's actual position at the turn's end, so a moving
target is handled when its movement is known. `approach` uses the target's actual position at the action's end.
`target_id` may be a character or a present scene object, but not the acting character itself.

A 180-degree turn chooses the negative direction. Turns use smoothstep interpolation along the shortest arc.
Turns are checked against obstacles with the mannequin's enclosing radius and hold the previous orientation when
blocked.

## Seated people and moving objects

Every entry of `characters` accepts the four actions, `HUMAN` and `OBJECT` alike. Actions of an `OBJECT` are compiled
into `object_tracks`; an `OBJECT` does not avoid obstacles, has no speed limit, and sees its target at its scene position.

- A person whose centre lies in the footprint of an `OBJECT` chair (at most 1.6 m wide, holding nobody else) can `turn`
  and `face_target`. The chair turns with them, about the person, and appears in `object_tracks`.
- If the chair has its own actions, the person rides on it, and the person's `turn` and `face_target` are performed by both.
- A person on any `OBJECT` with an authored `object_tracks` entry is carried by it; their own actions are reported as ignored.
- `move_to` and `approach` of a person in such a chair take them out of it: the mannequin slides straight out, preferably
  the way it faces, then walks around the chair, which stays where it is. Later turns no longer move the chair. To drive
  the person together with the chair, give the action to the chair. The body height does not change.
- Scene furniture, shared seats and larger objects still block a turn.

## Movement

Movement uses the deterministic A* search in `navigation.py`:

- Grid step 0.10 m, safety gap 0.05 m.
- Walls, furniture and equipment whose vertical range overlaps the mannequin are obstacles. Openings and
  placeholders are not.
- The character is enclosed by its rendered mannequin radius, not by an oversized body box.
- Every route segment and every shortcut is checked continuously, including diagonal moves. The search fails
  closed rather than returning an unverified route.
- Other characters count as time-dependent obstacles. A movement planned later avoids the earlier movement's
  swept corridor over the overlapping interval, so two simultaneous walks cannot cross. Movements whose
  intervals do not overlap may use the same space at different times.

The character walks with a trapezoidal speed profile: 2.0 m/s^2 acceleration and braking, at most 1.6 m/s.
The profile accelerates from rest, cruises and brakes to rest, and covers the route in the authored interval
when the interval is long enough. If the route needs more time, the character covers only the distance that
fits at that speed; the action is reported as `shortened` and is never sped up unnaturally. If the goal is
unreachable or inside geometry, the nearest reachable point is used and the action is reported as `adjusted`.
If neither the start nor any route is valid, the action is reported as `blocked` and the character stays at its
last safe position.

A start that lies inside the 0.05 m safety margin, but not inside the actual mannequin envelope, is allowed to
move with `clearance_gap_m: 0`. This keeps authored positions next to furniture usable. A start that intersects
the actual mannequin envelope is blocked.

During a move the body turns toward the direction of travel at up to 240 degrees per second. At a polyline corner
it follows the new direction. The final orientation is the last travel direction; a subsequent `turn` or
`face_target` action can rotate the body to a target after the move. A blocked or zero-distance move leaves the
orientation unchanged.

## Camera integration

The camera consumes the same actual per-frame state as the renderer:

- A `metric` camera is checked at every rendered frame and may be translated as a whole by Smart Camera
  Placement. A fixed camera can stay fixed while characters pass it.
- A `subject_relative` camera re-derives its world pose from the subject's actual position and orientation at
  every frame while the subject moves or turns, so the authored view follows the subject.
- An `ots` shot keeps the solved shoulder side. While the foreground or target moves, it first tries a rigid
  shoulder follow, then re-solves at one-second, half-second and quarter-second keys. A follow is accepted only
  if the over-the-shoulder composition and face visibility hold at sampled rendered frames. Otherwise the
  solved static placement is kept.
- Cameras are checked against characters at their actual poses over time, not only against their start
  positions. A camera that would enter a character is not accepted.

Character motion is global to the take, so a character keeps its position and orientation across shot cuts.
Moving characters are not represented by their entire swept corridor for camera collision, because that would
forbid a camera that follows behind a walking foreground; the time-aware check uses the pose at each frame and
the swept pose between frames instead.

### Subject-follow example

`subject_relative` keyframes describe the camera around the subject, not a world position. The camera is
re-derived from the subject's actual position and orientation at every frame while the subject moves or turns.

```json
{
  "shot_id": "follow_niza",
  "start_s": 0.0,
  "end_s": 5.0,
  "mode": "subject_relative",
  "subject": {"char_id": "niza", "view": "three_quarter", "side": "left"},
  "keyframes": [
    {"time_s": 0.0, "distance_m": 3.0, "vertical_angle_deg": 2.0, "fov_y_deg": 45.0},
    {"time_s": 5.0, "distance_m": 2.4, "vertical_angle_deg": 2.0, "fov_y_deg": 42.0}
  ]
}
```

`view` is `frontal`, `three_quarter`, `profile` or `back`; `side` is `left` or `right` and is required for
`three_quarter` and `profile`. `distance_m` is measured from the camera to the eye point; positive
`vertical_angle_deg` is above the eye.

### Dynamic over-the-shoulder example

An `ots` shot has no keyframes. `side` is `auto`, `left` or `right`; `framing` is `medium`,
`medium_closeup` or `closeup`; `movement` is `static`, `slow_zoom_in` or `slow_push_in`.

```json
{
  "shot_id": "ots_tair_chara",
  "start_s": 2.0,
  "end_s": 6.0,
  "mode": "ots",
  "foreground_id": "tair",
  "target_id": "chara",
  "side": "auto",
  "framing": "medium_closeup",
  "movement": "static"
}
```

If either character moves during the shot, the solved shoulder side is kept and the camera first tries a rigid
shoulder follow, then re-solves at one-second, half-second and quarter-second keys. The rendered edit and Debug
Map report the actual movement as `static` or `follow`. If no safe follow composes, the solved static OTS
placement is kept.

### Complete document example

```json
{
  "schema": "spatialdirector.camera/1",
  "duration_s": 10,
  "aspect_ratio": "16:9",
  "shots": [
    {
      "shot_id": "static_wide",
      "start_s": 0.0,
      "end_s": 4.0,
      "mode": "metric",
      "keyframes": [
        {"time_s": 0.0, "position_m": [-3.0, 1.7, -3.0], "look_at_m": [0.0, 1.2, 0.0], "fov_y_deg": 40.0}
      ]
    },
    {
      "shot_id": "follow_niza",
      "start_s": 4.0,
      "end_s": 7.0,
      "mode": "subject_relative",
      "subject": {"char_id": "niza", "view": "three_quarter", "side": "left"},
      "keyframes": [
        {"time_s": 4.0, "distance_m": 3.0, "vertical_angle_deg": 2.0, "fov_y_deg": 45.0},
        {"time_s": 7.0, "distance_m": 2.4, "vertical_angle_deg": 2.0, "fov_y_deg": 42.0}
      ]
    },
    {
      "shot_id": "ots_tair_chara",
      "start_s": 7.0,
      "end_s": 10.0,
      "mode": "ots",
      "foreground_id": "tair",
      "target_id": "chara",
      "side": "auto",
      "framing": "medium_closeup",
      "movement": "static"
    }
  ],
  "character_actions": [
    {"char_id": "tair",  "action": "move_to",     "position_m": [1.4, -1.5], "start_s": 0.0, "end_s": 3.0},
    {"char_id": "chara", "action": "move_to",     "position_m": [-1.3, -1.5], "start_s": 0.0, "end_s": 5.0},
    {"char_id": "tair",  "action": "face_target", "target_id": "chara", "start_s": 5.2, "end_s": 6.0},
    {"char_id": "chara", "action": "face_target", "target_id": "tair", "start_s": 5.2, "end_s": 6.0},
    {"char_id": "niza",  "action": "turn",        "angle_deg": 270.0, "start_s": 0.0, "end_s": 1.2},
    {"char_id": "niza",  "action": "move_to",     "position_m": [0.4, 1.5], "start_s": 4.0, "end_s": 6.5},
    {"char_id": "irma",  "action": "face_target", "target_id": "niza", "start_s": 4.0, "end_s": 5.0},
    {"char_id": "irma",  "action": "approach",    "target_id": "niza", "distance_m": 0.9, "start_s": 6.5, "end_s": 9.0}
  ]
}
```

## Status and output

Each action result contains:

- `index`, `char_id`, `action`, `requested`, `start_s`, `end_s`
- `status`: `completed`, `adjusted`, `shortened` or `blocked`
- `reason`: `null` or a short explanation
- `initial_position_m`, `final_position_m`
- `initial_orientation_deg`, `final_orientation_deg`
- `interpolation`: `smoothstep_shortest_arc`
- movement only: `goal_position_m`, `goal_adjusted`, `path_m`, `path_length_m`, `covered_distance_m`,
  `peak_speed_m_s`, `acceleration_m_s2`, `clearance_gap_m`, `trajectory_m`

`trajectory_m` samples the actual movement every 0.1 s with `time_s`, `position_m` and `orientation_deg`.
The action records are written inside `[RENDERED CHARACTER MOTION JSON]` in `COMPILER_INPUT`.

Per-frame character position and orientation are shared by the RGB renderer, ID buffers, scene projection,
orientation descriptions, compiler output, caches and Debug Map. The Debug Map receives `character_states`
(current position and facing), `character_trajectories` (drawn paths) and the same `character_motion` records.

## Known limitations

- Movement is horizontal only. The mannequin stays on its authored base height.
- No skeletal, head, gaze, hand or facial animation is produced; only the existing mannequin moves and turns.
- Simultaneous routes are conservative: a later movement avoids the earlier movement's whole swept corridor
  during the overlapping interval, so a crossing that would be safe at different times can be rejected.
- A time-shortened move stops on the route at a plausible distance; it does not wait and continue later.
- Dynamic OTS keeps the initially solved shoulder side. If the characters turn so that this composition is
  impossible, the solved static OTS placement is kept instead of switching shoulders.
- Composition narration in `COMPILER_INPUT` evaluates the rendered state at every unique camera/character pose.
  Static scene ID masks are cached for the current camera pose, so a static camera watching moving characters
  avoids repeated static-entity rasters. A moving camera still re-evaluates the whole scene per pose.
- The obstacle set is the authored resolved scene. No new geometry is inferred.
