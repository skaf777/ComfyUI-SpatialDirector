# ComfyUI-SpatialDirector

ComfyUI nodes that turn a metric scene from a take packet into a graybox previs, a computed composition and
a spatial report for a prompt compiler.

| Node | Purpose |
| --- | --- |
| `SpatialDirector Packet` | Splits a `TAKE_PACKET` into the artistic prompt, the resolved scene JSON and a compact spatial brief. |
| `SpatialDirector Render` | Projects the metric scene through the storyboarder's camera at 24 fps, writes the composition, renders a 640x360 graybox previs `IMAGE` batch and emits `DEBUG_DATA`. |
| `SpatialDirector Debug Map` | Draws the staging, the character colours and every shot camera on an interactive top-down map. |

Version 1.3.0. Versions follow Semantic Versioning.

## Requirements

- ComfyUI with the V3 node API (`comfy_api.latest`); tested on 0.44.0.
- `numpy` and `torch`, both already part of ComfyUI.
- No models to download, no extra pip packages, no network access.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/skaf777/ComfyUI-SpatialDirector.git
```

Restart ComfyUI.

## Inputs

`SpatialDirector Packet` reads the take packet text: a `[SCENE LOCK]`, a `[TAKE PROMPT]` and a
`[TAKE PACKET JSON]` block holding the resolved spatial scene.

`SpatialDirector Render` reads the `[CAMERA JSON]` block of the storyboard result plus `SCENE_JSON` and
`DURATION` from the packet node. Characters stay static and no video file is written.

## Over-the-shoulder camera

An `ots` shot is specified without keyframes. IDs refer to two distinct, present characters in `SCENE_JSON`:

```json
{
  "schema": "spatialdirector.camera/1",
  "duration_s": 10,
  "aspect_ratio": "16:9",
  "shots": [{
    "shot_id": "shot_01", "start_s": 0, "end_s": 10,
    "mode": "ots", "foreground_id": "tair", "target_id": "chara",
    "side": "auto", "framing": "medium_closeup", "movement": "static"
  }]
}
```

`foreground_id` identifies the person whose shoulder is in the foreground; `target_id` identifies the face
being filmed. `side` is `auto` (default), `left` or `right`, relative to the foreground character. `framing`
is `medium`, `medium_closeup` (default) or `closeup`. `movement` is `static` (default), `slow_zoom_in` or
`slow_push_in`. Shot times are absolute seconds. IDs and `mode` are required; the ordinary document and shot
timing rules apply. OTS does not accept authored `keyframes`.

The bounded search uses mannequin head, shoulder and face geometry and conservative box collision and
occlusion checks. It produces world-space keyframes without moving the scene. The selected movement may be
reduced or held static if the sampled trajectory fails the composition checks. When no OTS candidate passes,
the camera searches for a frontal or three-quarter portrait of the target; if even that is unavailable, Render
reports an error. This is a sampled geometric search, so a fallback does not prove that no continuous solution
exists. The rendered edit in `COMPILER_INPUT` and Debug Map report the actual composition, side, movement and
world-space keyframes, including a fallback.

## CAMERA-RELATIVE ORIENTATION

`SpatialDirector Render` appends a `CAMERA-RELATIVE ORIENTATION` block to the shot composition description.
The block is carried inside `[SHOT COMPOSITION DESCRIPTION]` in `COMPILER_INPUT`; `SPATIAL_TEXT`,
`CAMERA_JSON`, `PREVIS_FRAMES` and the other outputs are unchanged.

Every value is read from `SCENE_JSON` and from the camera that was actually rendered, that is the keyframes
after Smart Camera Placement projected at each frame time. Only body orientation is used: the previs models
no head turn, gaze or expression.

### Anatomical side of the shot

The camera is placed on the character's anatomical side rather than only somewhere around them. The side is
derived from the signed horizontal angle between the character's facing direction and the camera:

| Magnitude | Side |
| --- | --- |
| below 22.5 deg | `front` |
| 22.5 to 112.5 deg | `left` or `right` |
| above 112.5 deg | `rear` |

The camera rise above or below the character's eye is reported in metres next to the side.

### Signed view angle

The horizontal view angle is signed: positive places the camera on the character's anatomical left, negative
on the anatomical right. The magnitude selects the view type: `frontal`, `front three-quarter`, `profile`,
`rear three-quarter` or `rear`. The unsigned angle in the rendered composition cannot distinguish the two
sides; this block can.

### Screen direction of the body

The body is described on screen as `screen-left`, `screen-right`, `toward camera` or `away from camera`,
together with the body axis angle from the camera's view direction. The longitudinal axis reads as toward or
away from the camera inside the frontal and rear view cones, and as a screen direction otherwise.

### Relations with visible and off-screen objects

Every wall, opening and object is related to the character twice: on screen, as one of eight sectors plus
`same` (right, lower-right, below, lower-left, left, upper-left, above, upper-right), and in the character's
anatomical frame as left or right with the lateral offset, in front of or behind with the forward offset, and
the horizontal distance in metres.

Objects that cannot be placed on screen say so instead of receiving a position: behind the camera or at the
near clip. Objects outside the frame report their exit direction. Objects cropped by a frame edge list the
clipped edges. Each object's own visibility and camera placement (depth band, depth in metres, lateral offset
from the camera axis) is listed once per shot under `SCENE OBJECTS`, so it is not repeated under every
character.

### Visibility from the rendered image

Visibility in this block is what the previs actually shows. The ID buffer of the rendered frame decides
whether a character or an object is visible, not only whether its box falls inside the frame. A wall in front
of an object hides it: the object is reported as `not visible` even though its projected position is still
known, and its screen sector in a character relation is annotated `(not visible; projected position)`. Hidden
objects keep their depth and lateral placement, because Smart Camera placement still needs the relation.

Openings and placeholders are not rasterized as bodies, so they stay projected landmarks: they are reported
as `in-frame spatial landmark` and are not affected by the buffer test.

### Objects linked to every visible character

Each object is related to every character that is visible in the shot, not only to the nearest or first one.
A character that never appears in the shot gets a single line saying so and no relations, because there is no
rendered camera to measure against. The block also prints `visible characters: N (...)` at each point where
the set of visible characters changes, so a reader can tell who is on screen without scanning the relations.

### Composition changes over time

The block prints the first visible frame of each character and then only the changes, each with its exact
frame time. Changes are reported at 5 degree view and body-axis steps, 0.5 m depth steps and 45 degree screen
sectors, so a static shot stays one entry per character while a moving camera or character produces a
timestamped list. Changes are separated into camera, body and object relations, so a reader can tell which of
them moved.

A character that leaves the shot and later returns is measured again: its previous camera, body and relation
signatures are dropped while it is hidden, so the block reports the new orientation instead of a stale
comparison.

Example, values shortened:

```
CAMERA-RELATIVE ORIENTATION:
Method: body orientation only, from SCENE_JSON and the camera that was rendered; ...
At 00:00.000: visible characters: 1 ("Character" ["character"]).
"Character" ["character"] (visible in 3/3 frames):
At 00:00.000:
- Camera views the anatomical left side; signed horizontal view angle 74.3 deg from the character facing; 74-degree front three-quarter view; the camera is 4.10 m from the eye, 0.15 m above the eye.
- The body faces toward screen-right; the body axis is 88.2 deg from the camera's view direction.
- "Table" ["table"]: to the screen-left of and below the character; in front of and to the anatomical left of the character (anatomical left 0.85 m, forward 1.20 m, 1.47 m away).
- "Lamp" ["lamp"]: to the screen-right of and above the character (not visible; projected position); behind and to the anatomical right of the character (anatomical left -1.10 m, forward -0.80 m, 1.36 m away).
SCENE OBJECTS (visibility and camera placement; each object is listed once):
At 00:00.000:
- "Lamp" ["lamp"]: not visible; projected in frame; background, 5.60 m in front of the camera.
- "Window" ["window"]: outside the frame toward the upper-left; midground, 4.20 m in front of the camera, 1.10 m to the camera's left.
```

## Tests

```bash
python -m unittest discover -s tests
```

The suite covers the camera contract, projection, previs rendering, composition, DEBUG_DATA and the
camera-relative orientation block. Five Lab-03 integration tests read the packet named by the
`SPATIALDIRECTOR_TAKE_PACKET` environment variable and skip when that file is absent.
