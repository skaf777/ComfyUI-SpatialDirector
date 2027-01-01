# ComfyUI-SpatialDirector

ComfyUI nodes that turn a metric scene from a take packet into a graybox previs, a computed composition and
a spatial report for a prompt compiler.

| Node | Purpose |
| --- | --- |
| `SpatialDirector Packet` | Splits a `TAKE_PACKET` into the artistic prompt, the resolved scene JSON and a compact spatial brief. |
| `SpatialDirector Render` | Projects the metric scene through the storyboarder's camera at 24 fps, writes the composition, renders a 640x360 graybox previs `IMAGE` batch (the last authored frame is repeated to the smallest valid H3 17n+5 length) and emits `DEBUG_DATA`. |
| `SpatialDirector Debug Map` | Draws the staging, the character colours and every shot camera on an interactive top-down map. |
| `SpatialDirector H3 Compiler` | Compiles `SPATIAL_FACTS_JSON` with Semantic Compiler V2.0, or `PROMPT` with the explicit legacy V4 path, into the six-field MiniMax H3 prompt. No LLM is used. |
| `SpatialDirector Structure Control` | Adds frame-aligned structure control to an existing MiniMax H3 conditioning, optionally with the SolarRenderer Control LoRA. |

Version 1.21.0. Versions follow Semantic Versioning.

### Bloodshot action previs

Two optional nodes add an action previs computed by [Bloodshot](https://github.com/anomalyco/bloodshot) on another
computer. The existing nodes do not change, and with the switch OFF both nodes pass their inputs on unchanged.

- **SpatialDirector Bloodshot** goes between the storyboarder and `SpatialDirector Render`. It holds the `BLOODSHOT`
  switch and the `SERVER` address. ON sends the scene with its finished geometry, the storyboard and the optional `ACTION` text to the service.
  `ACTION` can be typed or come from any language model node; these nodes call no model themselves.
  The service's camera, `object_tracks` and `character_actions` replace the `[CAMERA JSON]` block, so `Render`
  describes the motion that the previs shows.
- **SpatialDirector Bloodshot Switch** goes on the wire that carries the clay previs into the H3 reference. ON passes the
  Bloodshot frames, repeated to a valid 17n+5 length, and does not request the clay render.

The service lives in [`bloodshot_service`](bloodshot_service/README.md) and runs on the other computer. ComfyUI never
imports it.

### Mundo for MiniMax H3

Install [ComfyUI-RefPack-Studio](https://github.com/skaf777/ComfyUI-RefPack-Studio) alongside SpatialDirector. Put `mundo_lora.safetensors` in a registered ComfyUI LoRA directory and choose it in **MiniMax H3 Reference to Video AutoCache**. **SpatialDirector Mundo Previs** reads `SCENE_JSON` and `JIT_WORLD_DATA` from the same take. The selected shot needs 124 continuous frames at 24 fps.

- [Mundo LAB-03 test](examples/Mundo_LAB03_Test.json) shows the direct AutoCache connections. Select your installed model files and supply the reference photos.
- [H3 Base Studio with the three-way switch](examples/H3_Base_Studio_Mundo_Switch.json) uses the built-in **Branch** at **#751**. Choose **Mundo** there and set the LoRA strength on **#614**. **Clay** and **WorldRender** restore their respective first-pass routes. This Studio graph also uses its existing third-party node packs. Supply your own media, director instructions and provider settings.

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
`DURATION` from the packet node. It applies the optional `character_actions` timeline, projects the scene at
24 fps and writes the computed composition of each shot. `PREVIS_FRAMES` repeats the final authored frame to
the smallest valid MiniMax H3 17n+5 frame count (for example 240 authored frames become 243 RGB frames);
camera, geometry and spatial-data timelines stay at the authored duration. No video file is written.

## Render outputs

`PROMPT` is Semantic Compiler Input V4. It has five readable blocks: `[REFERENCE BINDINGS]`,
`[WORLD LAYOUT]`, `[CHARACTER STAGING]`, `[SHOT COMPOSITIONS]`, and
`[APPEARANCE AND PERFORMANCE]`. The first four are built directly from the resolved scene,
camera and rendered visibility; the last is the original artistic prompt. An optional
`[SPATIAL SYMBOLIC MAP v1.0]` block (see below) sits between `[CHARACTER STAGING]` and
`[SHOT COMPOSITIONS]`. `COMPILER_INPUT`
remains the original full diagnostic package. `CAMERA_JSON`, `SPATIAL_TEXT`, `DIAGNOSTICS`,
`PREVIS_FRAMES`, and `DEBUG_DATA` retain their existing roles.

`SPATIAL_FACTS_JSON` is the versioned structured contract for Semantic Compiler V2.0. It is
built from the same resolved analysis and contains typed facts (identity, reference, position,
orientation, relative position, distance, alignment, support, containment, contact, screen
bounds, screen order/overlap, screen axis, visible area, depth, visibility, occlusion, crop,
camera relation and temporal events) with explicit coordinate frames, temporal scopes, source
and certainty. It contains no model instructions and never carries the rendered prose.

`RESOLVED_CINEMATIC_SCENE` is an English scene description for a downstream cinematic
prompt compiler. Connect the original SceneForge take to the optional `ORIGINAL TAKE`
input to include its authored appearance and timed performance. Optional `REFERENCE
METADATA` is a JSON object; for example, `{"video":{"number":1},"audio":{"number":1,
"role":"voice timbre only","speaker_id":"character-id","voice_id":"S1"}}` declares
the actual reference assignments. Unspecified video/audio numbers are not inferred.
Frame-derived changes use Render's stored ID/depth states; without the original take or
reference metadata, the output reports only the available information.

## Semantic Compiler V2.0

The V2.0 pipeline is:

```text
Render analysis
  -> typed Semantic Fact Registry (SPATIAL_FACTS_JSON)
  -> Semantic Content Planner
  -> Semantic Validator
  -> Controlled Language Realizer (named templates)
  -> protected spatial fragments + compilation manifest
  -> restricted artistic additions
  -> protected six-field H3 assembly
```

Connect `SpatialDirector Render` `SPATIAL_FACTS_JSON` to `SpatialDirector H3 Compiler`
`PROMPT`. Connect `PERFORMANCE_JSON` when curated appearance, actions, delivery, soundscape
or music are available; otherwise appearance and environment are read from the author block
and speech from the structured `[SPEECH EVENTS]` block.

The compiler is fail-closed:

- Every mandatory fact is traced to a fragment and to a manifest entry.
- A required fact without a realization stops compilation; it is not shortened away.
- Contradictory screen order/overlap, screen facts on non-visible entities, unknown
  identifiers, invalid ranges and unresolved temporal intervals are rejected.
- Full mathematical projection and visible bounds are separate: `projected_bounds` may lie
  outside the frame and keeps its source coordinates; `screen_bounds` is only confirmed or
  approximate visible bounds inside the frame. Clipping is a derived intersection, not proof
  of visibility.
- Protected fragments carry a checksum and template parameters; editing one is rejected.
- Unknown visibility stays `unresolved`; it is never rewritten as visible, occluded or
  behind-camera.
- The editor may add only structured, non-spatial performance additions. Text that could
  introduce a position, direction, crop, camera or reference instruction is rejected and
  diagnosed while the valid spatial prompt is kept.
- The compilation manifest, fact ids, JSON contract and diagnostics never reach H3.

The old path remains available unchanged: connect Render `PROMPT` (V4 text) to the same
node for the legacy text parser. It is an explicit compatibility mode, not the source of
V2.0 spatial facts.

V4 gives each permanent fact once in `[WORLD LAYOUT]`, states character stations and body
directions in `[CHARACTER STAGING]`, and gives each rendered shot a camera, character,
foreground/midground/background, offscreen, and movement section. Group orientation statements are
start-of-take and only claim worktop or mutual facing when every member's actual body vector supports
it; later turns are reported as timed intervals. Equipment order keeps world order separate from
projected screen groups, and overlapping screen spans are grouped rather than forced into a
left-to-right sequence. V4 does not send per-frame `set`/`remove` patches, technical entity IDs or
rejected camera variants. Screen directions, world directions and anatomical directions are named
separately. Screen bounds are normalized frame coordinates. Physical visibility uses ID-buffer pixels,
while OPEN and CUSTOM visibility is based on approximate depth-tested proxies. An opening is a projected
reference plane, not a visible physical surface; surfaces observed behind it are named as observed, not
as a surface. Character body direction does not represent gaze. Camera centre depth is not a wall
surface distance. Station, on-surface and containment wording is derived from oriented bounds and does
not assert physical contact unless the source data does.

## Spatial context and visibility reporting

Visible composition always uses the scene ID buffer: objects with no visible pixels are grouped under
`NOT VISIBLE`, partially visible objects use their visible bounds, and physical relations remain in the
spatial context. Landmarks such as openings and placeholders are projected reference volumes, not physical
surfaces.

`SpatialDirector Render` has four independent switches:

- `FULL SPATIAL CONTEXT` (ON by default) includes the complete scene and spatial relationships, including
  objects outside the frame. OFF filters the compiler scene to objects entering the field of view.
- `OBJECT OCCLUSION` (OFF by default) adds occlusion states, visible and isolated pixel counts, occluder IDs
  and sampled reference visibility when ON. OFF suppresses these object occlusion details.
- `PERIPHERAL VISION` (ON by default) adds a `[PERIPHERAL SPATIAL CONTEXT]` section (schema
  `spatialdirector.peripheral_context/2`) to `COMPILER_INPUT` without changing the frame. Static data for
  every non-character entity and every character sits in the `objects` and `characters` catalogs, including
  explicit wall associations and a single spanning wall within 0.3 m when exactly one qualifies. Each shot
  starts with an `initial` state and then lists sparse `changes` that merge over it in order: every
  non-character entity is sorted into `VISIBLE` (pixels in the scene ID buffer), `PERIPHERAL` (outside the
  frame but inside the configured virtual area) or `OFFSCREEN` (with a reason distinguishing occlusion,
  behind-camera geometry and objects outside the virtual area). Per-frame entries
  carry category, screen bounds and side, camera-space depth and band, virtual peripheral edges for walls and,
  for visible walls, local bounds measured from the ID buffer. Anatomical and screen relations for characters
  visible in the shot are in `SHOT COMPOSITION DESCRIPTION`; relations to characters not visible in the shot
  are in `SPATIAL_TEXT`, not here.
  Cardinal labels for world position and facing come only from the explicit `cardinal_directions` of the
  scene map. The section's `method` block states the thresholds used for bounds, depth, wall bounds, camera
  position and camera forward; categorical changes apply immediately.
- `PERIPHERAL LEFT (°)` and `PERIPHERAL RIGHT (°)` independently add 0–90 degrees per side
  (default 20° each). `PERIPHERAL HORIZONTAL (°)` adds the same angle to both sides (default 0°);
  each combined setting is capped at 90°. `PERIPHERAL VERTICAL (°)` adds 0–90 degrees per side
  (default 21°). The resulting calibrated half-angle is capped at 89.5° for perspective projection.
  The virtual area is a rectangular camera-space angular frustum, with tangent limits reported per camera
  state; the real lens distortion still determines the actual frame and visibility. Zero disables extension
  along that side. Defaults approximate the previous fixed 2x frame for a 50° vertical FOV; no fixed angle
  reproduces it for every FOV. The Debug Map draws the current horizontal virtual boundaries in orange and
  labels the vertical angle; its top-down view cannot display the vertical extent.
- `ASCII SPATIAL MAP` (OFF by default) adds the SSM 1.0 block to `PROMPT` and a `SCREEN MAP` to every
  rendered shot. It changes no other output and never triggers a new render or spatial analysis. See
  “Spatial Symbolic Map (SSM 1.0)” below.

When `PERIPHERAL VISION` is OFF and the scene contains characters, Render still emits a compact
`[CHARACTER VISIBILITY]` section (schema `spatialdirector.character_visibility/1`). It carries the character
catalog with proxy colour, position and orientation, plus each shot's `initial` states and the `changes` that
alter them. Without virtual angles the categories are `VISIBLE` (ID-buffer pixels, including partial),
`OCCLUDED` (fully blocked in the real frame), `UNKNOWN` (missing geometry or an unresolved raster) and
`OUTSIDE` (not in the frame or explicitly absent), each with an optional reason. The catalog also records the
take-wide `take_status` and `observed_states`. With `PERIPHERAL VISION` ON the same states ride inside the
peripheral section, where `PERIPHERAL` can also appear.

`PERSPECTIVE` (0–100, default 31.25) sets the lens character of the projection and the maximum
vertical FOV Smart Camera Placement may use. 0 is rectilinear, 100 is an extreme fisheye. It maps
linearly to an FOV cap of 30–110°, tangent scale 1.00–1.15 and barrel distortion 0.00–0.03; the
default gives a 55° cap. The selected projection is used by PREVIS, the ID buffers, the spatial
analysis and `COMPILER_INPUT`, and is part of the Render result cache.

The four switches do not change PREVIS frames, geometry, navigation or camera placement.
`PERSPECTIVE` changes the lens projection, not the geometry, navigation or authored cameras. The enabled peripheral angles are part of the text
result cache key. Analysis and PREVIS frames use a shared base cache; angle-independent compiler descriptions
have a separate cache, so changing only the peripheral angles recomputes the peripheral section and Debug Map data.
The description cache retains compressed per-frame buffers up to 64 MiB, evicting older buffers as needed; an
evicted buffer is recomputed without reducing resolution or sampling frequency.

## Spatial Symbolic Map (SSM 1.0)

`ASCII SPATIAL MAP` on `SpatialDirector Render` is OFF by default. ON adds one
`[SPATIAL SYMBOLIC MAP v1.0]` block to `PROMPT`, between `[CHARACTER STAGING]` and
`[SHOT COMPOSITIONS]`, and a `SCREEN MAP` inside every rendered shot. With the switch OFF the
`PROMPT` is byte-identical to the previous release. The switch is part of the Render result cache
only, so toggling it never re-renders, re-runs Smart Camera or rebuilds the composition;
`CAMERA_JSON`, `PREVIS_FRAMES`, `SPATIAL_TEXT` and `COMPILER_INPUT` do not change.

SSM is a formatter over the resolved scene, camera, raster states and the shared
`SpatialFactStore`. It does not re-project the scene, re-decide visibility or parse generated
text. The block states:

- `ENTITY REGISTRY` — canonical label, immutable source ID, kind, geometric centre, base, size,
  yaw and picture; camera rows carry shot, initial frame, time, position, look-at and vertical
  FOV. Codes are base36 per category: `W` wall, `D` door, `A` opening, `V` window, `O`
  object/equipment/furniture, `L` reference landmark, `P` character, `C` camera. Doors and
  windows are recognised only from an explicit source `type`, never from a name. Codes are
  assigned once from the full `EntityRegistry` and stay stable across shots, movement and
  visibility filtering. Duplicate source IDs get separate codes and an explicit warning.
  Unresolved geometry stays registered and is not placed in the grid.
- `WORLD MAP` — start-of-take XZ layout on square metric cells, preferably 0.5 m, at most
  64×64, with a finer cell for compact scenes and a larger one for large scenes. Rotated
  footprints are tested as true oriented rectangles, not axis-aligned boxes. Characters and the
  time-0 camera are position markers. A shared cell lists every code joined by `+`; `.` means no
  registered geometry in that quantized cell, not guaranteed free space.
- `RELATION GRAPH` — the existing wall, opening, parent, bounds, equipment-order and
  body-direction facts, one relation per line. Ambiguous parents stay ambiguous.
- `SCREEN MAP` — one 32×18 grid (rows follow the frame aspect) per rendered shot at its initial
  frame, placed from the existing screen bounds. Entities are listed separately as
  `VISIBLE_RASTER`, `VISIBLE_PROXY`, `REFERENCE_PLANES`, `PERIPHERAL`, `OCCLUDED`,
  `BEHIND_CAMERA`, `OUTSIDE_VIEW`, `UNRESOLVED` and `NOT_PRESENT`; only raster, proxy and
  reference-plane markers enter the grid.

The fixed header states that the world map is physical XZ layout, the screen map is one
rendered frame, grid cells are quantized, exact facts override the grid and shared cells do not
establish physical contact or occlusion.

## Character actions and movement

The optional top-level `character_actions` array in `[CAMERA JSON]` turns and moves the existing mannequins
inside the take. Four actions are supported:

```json
"character_actions": [
  {"char_id": "tair", "action": "turn", "angle_deg": 270, "start_s": 0, "end_s": 1.2},
  {"char_id": "chara", "action": "face_target", "target_id": "tair", "start_s": 1.5, "end_s": 2.2},
  {"char_id": "niza", "action": "move_to", "position_m": [1.04, 1.2], "start_s": 2, "end_s": 5},
  {"char_id": "irma", "action": "approach", "target_id": "niza", "distance_m": 0.9, "start_s": 5, "end_s": 7}
]
```

`move_to` takes a horizontal goal `[x, z]` in metres; a three-value `[x, y, z]` is accepted and `y` is ignored.
`approach` stops on the line from the target through the character's current position at `distance_m` metres.
Times are absolute seconds inside the take, and intervals of one character cannot overlap. Full field rules are
in `CHARACTER_ACTIONS.md`.

Movement reuses the A* search in `navigation.py` on a 0.10 m grid with a 0.05 m safety gap. Obstacles include
walls, furniture and equipment whose vertical range overlaps the mannequin. Other characters are obstacles for
the periods when their movement overlaps; a character planned later avoids the earlier character's swept
corridor, so simultaneous moves cannot cross. The route is checked continuously between every pair of waypoints,
not only at rendered frames.

The character walks with an acceleration/deceleration profile and a peak speed of 1.6 m/s and 2.0 m/s^2. If the
interval is too short for the route, the character covers only what fits at that speed and the action is reported
as `shortened`; it is never sped up unnaturally. When the goal is inside geometry or behind a wall, the nearest
reachable point is used and reported as `adjusted`. If no route exists at all, the character holds its previous
position and the action is reported as `blocked`. A start already inside the 0.05 m safety margin uses the actual
mannequin clearance for that route and reports `clearance_gap_m: 0`.

During a move the body turns toward the path direction at up to 240 deg/s. A later `turn` or `face_target` action
can rotate it again at the destination. A blocked move keeps the previous orientation.

The camera reads the same timeline as the renderer. A fixed camera keeps its pose while characters pass it; a
`subject_relative` camera re-derives its pose from the subject's actual position and orientation at every frame;
an `ots` shot keeps the solved shoulder side and re-solves when the foreground or target moves, falling back to
the solved static placement when no safe follow exists. Camera paths are checked against moving characters at
their actual poses, and a camera that would intersect a character is never accepted.

`[RENDERED CHARACTER MOTION JSON]` in `COMPILER_INPUT`, the previs frames, the ID buffers, the visibility and
orientation reports, the Debug Map and the caches all use the same per-frame state. Each action record carries
its status, reason, planned path, covered distance, peak speed, sampled trajectory and final position and
orientation. The Debug Map draws each character's trajectory and its actual position and facing at the current
frame.

Movement is spatial only: the previs moves the existing mannequins and does not animate a skeleton, head, gaze
or expression.

## Previs optics

The final 640x360 projection expands the tangent of the authored half-FOV by `FOV_TANGENT_SCALE` (1.15)
and applies a radial barrel coefficient `BARREL_DISTORTION` (0.03), both defined in `projection.py`.
The output-to-source mapping is `source_ndc = output_ndc * (1 + k * output_radius_squared)`.
An overscan buffer supplies the peripheral pixels; colour, depth and object IDs use the same nearest-neighbour
sampling. Screen projections and visibility reports use the same optical mapping. Camera keyframes retain their
pre-calibration FOV and placement; `RENDERED EDIT JSON` records the calibration separately. The final projection is
always 16:9, matching the fixed previs dimensions, even when the camera document specifies a different aspect;
the specified aspect remains in use for camera placement.

## Contrast previs

`SpatialDirector Render` has a `CONTRAST PREVIS` switch, OFF by default.

ON renders the same geometry with a high-contrast environment palette: walls, furniture and equipment use
lighter, direction-shaded colours, and the floor carries a world-anchored 0.5 m grid whose lines fade out where
a pixel footprint can no longer resolve them. Characters keep their existing palette, so the proxy colours in
`RENDERED EDIT JSON` still identify them.

Only `PREVIS_FRAMES` changes. Geometry, depth, the ID buffer, the composition reports, `DEBUG_DATA` and camera
placement are computed from the same analysis in both modes. The switch is part of the previs cache key, so
toggling it renders the frames again instead of reusing the previous images.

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
`CAMERA_JSON` and `PREVIS_FRAMES` are unchanged by this block. PREVIS projection itself follows
`PERSPECTIVE`.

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
near clip. Each object's own visibility and camera placement (depth band, depth in metres, projected bounds
and screen coverage) are in `SCENE PROJECTION JSON` and `RENDERED SHOT COMPOSITION`, so they are not repeated
under every character. Frame cropping and exit direction derive from those bounds.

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
A character that never appears in the shot gets a single line saying so and no camera-relative orientation.
Its relations to scene objects are appended to the object lines in `SPATIAL_TEXT` as a compact
`not-visible characters` note, because there is no rendered camera to measure the screen relation against.
The block also prints `visible characters: N (...)` at each point where the set of visible characters changes,
so a reader can tell who is on screen without scanning the relations.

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
- "Table" ["table"]: to the screen-left of and below the character; object centre in front of and to the anatomical left of the character (anatomical left 0.85 m, forward 1.20 m, 1.47 m away).
- "Lamp" ["lamp"]: to the screen-right of and above the character (not visible; projected position); object centre behind and to the anatomical right of the character (anatomical left -1.10 m, forward -0.80 m, 1.36 m away).
```

## Unified spatial facts

The serializers read their measurements from `spatial_director/unified_spatial_facts.py` instead of
re-deriving them from coordinates. Each `SpatialFact` records its participants, coordinate frame,
relation, measurement and geometry basis, the value with units, the time scope and the source, plus an
uncertainty note where one applies. Sampled visibility, peripheral samples, raster wall bounds,
projected axes and screen intervals state their evidence limits rather than presenting sampled or
proxy values as exact.

A `SpatialFactStore` shares the expensive per-pose measurements for the duration of one serialization
or peripheral pass through `facts_scope()`; outside a scope the same functions measure directly, so
callers and tests do not need a store. The store is execution-scoped: no rasters or device buffers
survive the node. The Semantic Compiler Input serializer, the peripheral context and the full
`COMPILER_INPUT` use the same helpers for depth bands, frame edges, screen regions and virtual-frustum
tests.

`tests/test_unified_invariance.py` checks that joint scene/camera rotation and translation, arbitrary
body directions and every toggle combination leave `CAMERA_JSON` and `PREVIS_FRAMES` unchanged.

## Tests

```bash
python -m unittest discover -s tests
```

The suite covers the camera contract, projection, previs rendering, composition, DEBUG_DATA, the
camera-relative orientation block, character actions and navigation, object occlusion reporting,
the Semantic Compiler Input V4 serializer and the SSM 1.0 symbolic map. Five Lab-03 integration
tests read the packet named by the `SPATIALDIRECTOR_TAKE_PACKET` environment variable and
skip when that file is absent.

One acceptance test imports the node package, so it needs an interpreter where ComfyUI's `comfy_api` is
importable, for example ComfyUI's bundled Python with the ComfyUI root on `sys.path`.

### Placement bounds and opaque geometry

`position`, `size`, `orientation_deg`, and `primitive_type` describe placement bounds: where the
object is, how large it is, and how it relates to the rest of the scene. They do not decide what
blocks the view. `occlusion_geometry` does, and the previs mesh, the visibility rays, the ID buffer
and the sampled reports all read that one geometry.

Three modes:

- `{"mode": "solid"}` — the bounding primitive is opaque. It is drawn as a solid surface and blocks
  visibility. An object whose `primitive_type` is not `box`, `cylinder` or `sphere` (a door or a
  window, for example) occupies its bounds as a box.
- `{"mode": "open"}` — the bounds take part in spatial projection, placement and relations but never
  occlude and are not drawn as a solid surface. Use it for a manipulator, gantry, frame or cable run
  whose bounding box is mostly empty air.
- `{"mode": "components"}` (also accepted as `"custom"`) — only the listed primitives are opaque.

An object without `occlusion_geometry` is treated as `solid`: older packets keep the shape their
bounds describe. Walls and character mannequins are always opaque. Openings and placeholders are
always transparent. A door explicitly marked `state: "open"` stays transparent; `state: "closed"`
or no state is solid.

For compound equipment use `"mode": "components"` with a `components` array. Each component has
`primitive_type` (`box`, `cylinder`, or `sphere`), `center` and `size` objects with metre-valued
`x`, `y`, `z`, and optional `orientation_deg`. Component centers are offsets from the center of the
placement bounds in the object's local axes; component rotation is relative to the object. For
example:

```json
"occlusion_geometry": {
  "mode": "components",
  "components": [
    {"primitive_type": "box", "center": {"x": -0.8, "y": 0, "z": 0}, "size": {"x": 0.1, "y": 2, "z": 0.3}},
    {"primitive_type": "box", "center": {"x": 0.8, "y": 0, "z": 0}, "size": {"x": 0.1, "y": 2, "z": 0.3}}
  ]
}
```

Previs and visibility rays use the same component meshes, so a component that stands in front of a
body hides exactly that part of it and the open middle does not. Unsupported or incomplete
components do not become solid bounds. Visibility remains sampled and is not proof of the real
scene's appearance.

In SceneForge the same field is the **OCCLUSION TYPE** control of every Blocking Map object:
SOLID, OPEN or CUSTOM, with a component editor for positions, sizes and rotations. The saved map and
the TAKE PACKET carry the mode per object; walls, mannequins and non-physical markers show their
fixed mode and are not switchable.


### Optional CUDA rasterization and ray engine

`GPU ACCELERATION` on SpatialDirector Render is off by default. To enable it, install
the optional dependencies into the Python environment used by ComfyUI:

```powershell
python -m pip install --only-binary=:all: -r requirements-gpu.txt
```

The node uses ComfyUI's CUDA device unless `SPATIALDIRECTOR_CUDA_DEVICE` specifies a
CUDA device index visible to the process. It falls back to CPU if CUDA is unavailable
or a CUDA rasterization fails. Set `SPATIALDIRECTOR_PROFILE=1` for timing and GPU pool
statistics in the console. The first run includes CUDA compilation.

The same switch also controls the Spatial Ray Engine used by Smart Camera, OTS, scene
visibility and peripheral context. It prepares each entity's triangles once, caches exact
placement and occlusion queries, batches oriented-box and triangle intersections, and
caches character motion states. Small batches stay on the optimized CPU path; large triangle
batches may use the CUDA intersection kernel. If CUDA fails, the ray engine disables it for
the rest of that execution and continues on CPU.

Diagnostic ray-engine modes are selected with an environment variable; nothing is added to
the node UI:

```text
SPATIALDIRECTOR_RAY_MODE=legacy         original scalar CPU path (reference)
SPATIALDIRECTOR_RAY_MODE=optimized_cpu  prepared and cached CPU path
SPATIALDIRECTOR_RAY_MODE=auto           CPU for small work, CUDA for large batches
```

The default is `optimized_cpu` when `GPU ACCELERATION` is off and `auto` when it is on.
`SPATIALDIRECTOR_RAY_CUDA_THRESHOLD` overrides the minimum triangles × rays work sent to
CUDA (default 32768). Every cache is execution-scoped; no CUDA buffers survive the node.

Measured on the saved 10-second LAB-03 take:

| Run | Time | Speedup |
|---|---:|---:|
| Legacy CPU | 14.7 s | 1.00× |
| Optimized CPU | 8.2 s | 1.79× |
| CUDA rasterizer + optimized ray engine, warm | 6.5 s | 2.26× |

Smart Camera alone falls from 7.5 s to 1.9 s (3.9×). Outputs were compared for the
report-object-occlusion, full-context, peripheral and contrast switches and for several
PERSPECTIVE values; `CAMERA_JSON`, `COMPILER_INPUT`, previs frames and ID/depth buffers
matched the legacy path. Run `tests/benchmark_render.py` for the node and
`tests/benchmark_smart_camera.py` for camera placement. These numbers depend on the GPU,
driver and scene; the ray-engine CUDA path is used only when it beats the batched CPU path.
On the saved LAB-03 take the triangle batches stay below the threshold, so the ray engine
runs on CPU while the previs rasterizer still uses CUDA.

### Parallel CPU workers

With `GPU ACCELERATION` off, SpatialDirector Render draws and analyses the frames in separate
worker processes: half of the logical processors, 16 at most. They start with the render and
close when it ends. `SPATIALDIRECTOR_WORKERS` sets another number; `0` turns them off.
If a worker fails, the node finishes the remaining frames itself. Results do not depend on
the number of workers.

### SpatialDirector Structure Control (experimental)

Connect `SpatialDirector Render` → `PREVIS_FRAMES` to both `ref_video_1` of
`MiniMax H3 Reference to Video` and `structure_video` of this node. Connect that H3 node's
`positive` and `latent`, the H3 model, and the H3 video VAE to Structure Control. Use its
`model` and `positive` outputs with the usual H3 sampler; connect the original H3 latent
and negative conditioning directly to the sampler. Keep the existing prompt, image and
video references, audio inputs, and sampling settings.

For frame-aligned control, set Structure Control ON and select the SolarRenderer **Control
LoRA** from the normal ComfyUI LoRA folder. The original SolarRenderer package must be
installed at `custom_nodes/SolarRenderer` for its loader. Set `lora_strength` as needed;
select `none` if the Control LoRA was applied upstream. OFF passes the incoming model and
positive through unchanged. Do not apply the Control LoRA upstream when testing OFF as a
baseline. This node does not use the causal sampler, four-step LoRA, or silence wrapper.

The previs and Video 1 must be the same 24 fps frames. The guide is fitted to the target
canvas and trimmed to the H3 frame grid. A shorter previs controls only its available
aligned frames. Ref images and videos are preserved exactly as encoded by the H3 node;
`<Video 1>` and `<Picture N>` keep their existing numbering. Combining the LoRA with H3
references is experimental, and its effect on identity, spatial fidelity and lip sync
must be evaluated on the intended model and workflow.

## Cinematic Keyframes

Three nodes let the director pick from artistic images you authored for one scene, and turn
those picks into native MiniMax H3 keyframe guides at the real shot boundaries.

1. **SpatialDirector Shot Library** — feed it `STORYBOARD_INPUT` from `SpatialDirector Packet`,
   name a library and build it in the node's gallery (`NEW`, `ADD IMAGES`, per-card description,
   ON/OFF, delete). It appends `[AVAILABLE CINEMATIC KEYFRAMES]` to the request. The director
   sees only stable codes (`K01`, `K02`, …) and descriptions — never an image, a file name or a
   path. `SHOT_LIBRARY_JSON` carries the runtime manifest.
2. **SpatialDirector Keyframe Resolver** — takes the storyboarder's answer. It extracts the
   `[KEYFRAME BINDINGS]` block, checks the card codes against the library, checks the shot ids
   against `[CAMERA JSON]`, drops duplicates and invalid entries, and removes the service block.
   `CLEAN_STORYBOARD_RESULT` goes to `SpatialDirector Render` exactly as before, so no card id
   ever reaches the prompt.
3. **SpatialDirector Cinematic Keyframe Control** — connect `positive`, `latent` and `vae` from
   the H3 conditioning node, `SHOT_LIBRARY_JSON`, `KEYFRAME_BINDINGS`, and `DEBUG_DATA` from the
   same `SpatialDirector Render`. Each selected card is anchored at its shot's real
   `frame_start`, through the stock `MiniMaxH3AddGuide`. `KEYFRAME_TIMELINE` reports every
   resolved frame index and status; `DIAGNOSTICS` prints the timeline.

The images are stored under `ComfyUI/input/SpatialDirector/shot_libraries/<LIBRARY>/`
(`manifest.json`, `images/`, `thumbnails/`), never inside this node pack, so updating the pack
does not touch them. The manifest keeps a stable card UUID, a never-reused code, the content
sha256 and the revision. A changed or missing image is rejected instead of silently used.

The unified pair (`SpatialDirector Vision Director V2` → `SpatialDirector Keyframe Control V2`)
also keeps a small persistent response cache of its own, independent of ComfyUI's graph cache:
`<ComfyUI user directory>/spatialdirector/vision_director_v2_cache/v1/<sha256>.json`. Repeating
Queue with the same effective inputs reuses the completed storyboard without another HTTP request,
after a restart or a graph-cache eviction, and never re-runs the JPEG encoder or the analysis
writer on a hit. The key covers the actual request (system prompt, scenario, scene text, ordered
reference image bytes, request options, and only when the gallery is effective: library id,
ordered active card identities and original file SHA256 hashes, and the keyframe skill). With
`CINEMATIC KEYFRAMES` OFF the gallery id, cards, revisions, descriptions, analyses and keyframe
skill are excluded, so editing them does not invalidate an OFF answer; `KEYFRAME_DATA` stays
disabled. A response with `finish_reason=length` or `content_filter`, an empty or broken camera
block, an unclosed service block, a changed active gallery or a damaged cache file is never
served: it is reported as `CACHE NOT STORED` or `CACHE MISS` and the normal node path runs. The
cache keeps at most 256 entries, 128 MiB and 8 MiB per entry with oldest-access eviction, no TTL,
and stores only the storyboard result, raw response, safe request usage sizes and finish status —
no request payload, images, manifests, diagnostics or API key. To get a new storyboard change
the node's `SEED`; to clear this cache for the same seed, stop ComfyUI and delete only
`<ComfyUI user directory>/spatialdirector/vision_director_v2_cache/v1/`. The legacy three nodes
keep their previous behaviour and do not use this cache.

Only `anchor: "shot_start"` is supported. Frame indices are never calculated from the model's
timing: they come from the `frame_start` of the shot in `DEBUG_DATA`, so a cut at frame 80 stays
at frame 80 on the 17n+5 grid (240 render frames → 243 H3 frames). Ordinary `<Picture N>`,
`<Video N>` and `<Audio N>` references, the text embeddings, the audio conditioning, the AV
latent and any guide added earlier (for example by Structure Control) are preserved. An existing
guide on the same frame is reported as a conflict and left in place; a still inside a
full-length clip guide is added and reported as additive.

A card may carry optional structured metadata (`shot_modes`, `ots_foreground`, `ots_target`,
`characters`) for the spatial check. Only proved contradictions reject a card: a wrong shot
mode, a wrong OTS foreground/target, or none of the declared characters in the shot. A card
without metadata is reported as `UNVERIFIED`, not as verified. Disable any of the three nodes to
return to the previous workflow; nothing else changes.

After updating the node pack, a ComfyUI page that was already open keeps the node list it
fetched earlier. Run the frontend command **Refresh Node Definitions** (or reload the window /
restart the desktop app) once. The web extension performs that refresh automatically once per
session when it detects that its own three nodes are missing from the page.


