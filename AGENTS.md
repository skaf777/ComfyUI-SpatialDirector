# AGENTS.md

Project-specific notes for agents working on `ComfyUI-SpatialDirector`. Read this together with
the ComfyUI root `AGENTS.md`; the root file outranks this one.

Publication status: **published**. `origin/main` contains V4/V4.1, the `PERSPECTIVE` slider,
the Unified Spatial Facts stage, the CUDA/ray acceleration modules, the unified entity registry
and SSM 1.0 (version 1.15.0). `PUBLISH_UNIFIED_FACTS.md` is the published-tree handoff from the
earlier stage; `PUBLISH_V4_1.md` is the earlier V4.1 baseline; `GITHUB_PENDING.md` is the
publication record.

## Current state

The `PROMPT` output is **Semantic Compiler Input V4**. It is built in
`spatial_director/spatial_facts.py` and connected through `nodes.py`. The old V2/V3 compact
serializer (`compact_compiler.py`) was removed; do not reintroduce a second compiler input path.

An optional **ASCII SPATIAL MAP** switch (`SpatialDirectorRender` input, default OFF) adds the
SSM 1.0 block to `PROMPT` between `CHARACTER STAGING` and `SHOT COMPOSITIONS`, and a
`SCREEN MAP` inside every rendered shot. It is a formatter over the already resolved analysis
(`spatial_director/ascii_map.py`); it never re-renders, re-projects or re-decides visibility.
With the switch OFF the `PROMPT` is byte-identical to the pre-SSM output.

V4 is a serializer, not a second spatial engine. It consumes the existing structured analysis:

```text
Blocking Map
  -> existing mathematical engine
  -> existing structured analysis
     -> PREVIS
     -> CAMERA_JSON
     -> full COMPILER_INPUT
     -> spatial_facts.serialize(...) -> PROMPT
```

It must not re-project the scene, re-render frames, build new ID buffers, or parse V3 text back
into geometry.

`SpatialDirectorRender` also exposes **`PERSPECTIVE`**, a 0-100 slider with no degrees in the UI.
At `0` the projection is rectilinear, at `100` it is an extreme fisheye. It maps to a Smart Camera
vertical FOV cap of 30-110 degrees, tangent scale 1.00-1.15 and barrel distortion 0.00-0.03. The
default is 31.25 for a 55-degree FOV cap. The selected profile is stored in
`analysis["projection"]` and in `frame["projection"]`; use `pose_from_frame(frame)` for every
frame-derived `CameraPose`, not `CameraPose(frame[...])` without the profile.

## Non-negotiable constraints

- Do not change the mathematical engine, Blocking Map geometry, camera solving, visibility or
  occlusion math.
- Do not change `PREVIS_FRAMES`, `CAMERA_JSON`, `SPATIAL_TEXT`, `DIAGNOSTICS`, `DEBUG_DATA`, or
  the full `COMPILER_INPUT`.
- Exception: the `PERSPECTIVE` input intentionally changes projection-dependent PREVIS,
  `SPATIAL_TEXT`, `COMPILER_INPUT` and projection metadata. Do not extend that exception to any
  other output.
- Do not change Compiler SKILL or SceneForge.
- Do not add LLM calls, semantic prompt validators, automatic script rewriting, or scene-specific
  rules.
- Do not add new node outputs, buttons or switches without asking.
- Do not publish to GitHub.
- Never use git write commands unless the maintainer explicitly asks.

## Where the pieces live

- `spatial_director/spatial_facts.py` — V4 serializer, frame-state collector, group orientation,
  shot intervals, screen/world equipment grouping, author-text cleanup.
- `spatial_director/spatial_relationships.py` — pure footprint, axis, camera-side, screen-interval
  and visible-surface depth geometry used by the serializer. It does not render or move anything.
- `spatial_director/compiler.py` — `prepare_compiler_input(..., collect_compact=True)` stores the
  shared frame states; `finish_compiler_input` remains the full diagnostic package.
- `spatial_director/render_context.py` — `descriptions(..., state_observer=...)` exposes the
  already calculated `_frame_state` / `_shot_state` results without recomputing them.
- `spatial_director/nodes.py` — wires V4 to `PROMPT`; defines the `PERSPECTIVE` input and cache keys.
- `spatial_director/projection.py` — `ProjectionProfile`, `projection_profile()`,
  `pose_from_frame()` and the Smart Camera FOV cap.
- `spatial_director/render.py`, `render_context.py` — previs and ID-buffer projection.
- `spatial_director/compiler.py` — `COMPILER_INPUT` projection metadata.
- `web/spatial_director_render.js` — perspective slider icons.
- `tests/test_perspective.py` — slider scale, default, cache key and projection propagation tests.
- `spatial_director/character_motion.py` — applied turn/move timeline used by PREVIS and V4.
- `spatial_director/peripheral_context.py` — peripheral/offscreen states.
- `tests/test_spatial_facts.py` — V4 behavior tests.
- `tests/test_spatial_relationships.py` — pure geometry tests for rotated axes, footprint sides,
  screen intervals, projection and visible-surface depth.

## V4 rules that are easy to break

### Group orientation

- A shared furniture side does **not** imply a shared body direction.
- Opposite sides of furniture do **not** imply the characters face each other.
- Group statements are start-of-take only and must be supported by every member's actual body
  vector. Valid summaries are mutual along-axis facing, all facing the worktop, all facing away,
  or no summary.
- Do not compute "toward the worktop" from the vector to the furniture centre. Use the side normal
  from `_station`.
- Individual body direction must come from the resolved entity used by the renderer.

### Director turns and movement

- Blocking Map is the initial state.
- Successfully applied Storyboard turns/moves define later states.
- `analysis["character_motion"]` and per-frame `scene_entities` are authoritative.
- Describe changes as time intervals, including the state before and after a turn.
- If a Storyboard change was not applied, keep the Blocking Map state and state the reason
  (`sync` on the character, or a failed `character_action`).
- Do not substitute the script's literary wording for the resolved orientation.

### Equipment order

- World order along the furniture is separate from screen order.
- Compute screen spans for the actual shot camera.
- Group overlapping screen intervals; do not invent a left-to-right order inside an overlap.
- Only visible objects enter the shot equipment order. Offscreen objects stay in `WORLD LAYOUT`
  or the offscreen section.

### Character staging

- State each spatial fact once: station, position, body relation, equipment offsets.
- Centre-to-centre is not surface distance; say so once.
- Do not repeat percentages, coordinates and body direction in group lines.

## Tests

Run V4 tests from the custom node folder:

```powershell
python -m unittest discover -s tests -p "test_spatial_facts.py"
```

Node integration tests need ComfyUI's bundled Python. `python_embeded` ignores `PYTHONPATH`, so
insert paths with a small launcher or `-c`:

```powershell
& "D:\ComfyUI-torch2.9-cu130-cp313-v1.2\python_embeded\python.exe" -c "import sys,unittest; R=r'D:/ComfyUI-torch2.9-cu130-cp313-v1.2/ComfyUI'; N=R+'/custom_nodes/ComfyUI-SpatialDirector'; sys.path[:0]=[N,N+'/tests',R]; s=unittest.TestLoader().loadTestsFromName('test_stage_cache'); r=unittest.TextTestRunner(verbosity=2).run(s); raise SystemExit(0 if r.wasSuccessful() else 1)"
```

Known environment issue: five tests in `test_packet.py`, `test_debug_map.py` and `test_render.py`
read the external `J:\SceneForge\runtime\take-packet-lab03.txt` and expect `16 objects / 0 walls`;
that file currently contains `14 objects / 5 walls`. Those failures are external fixture
mismatches, not V4 regressions.

## Verification artifacts

Generated and ignored by git:

- `artifacts/lab03_semantic_input_v4.txt` — V4 from the saved LAB-03 analysis.
- `artifacts/lab03_semantic_input_v4_facing.txt` — saved geometry/cameras with the reported
  Chara-west / Tair-east / Niza+Irma-north orientations.

Hash checks on the saved LAB-03 input:

- `CAMERA_JSON`: `010735c4d416b45c2072dc32225a7473eafc65cf431a80d01dfc10da17863dac`
- full `COMPILER_INPUT`: `cdb632d8ab10da4b6d4dc096c186b50eb3ff38c98d7ea84330d29e558e3d7e39`
- `PREVIS_FRAMES`: `c632bea11a4d289822e7d33f21f39a8a03b04943eb72f6db130b29427ae164db`
- `SPATIAL_TEXT`: `e243c4a16ffee4313b749a40a7666d1c2eb0bfe85a180039183bc882a44ebcaf`

## `coordinate_frame_unverified` audit

The saved failing packets show:

- `frame_check.verified = false`
- `numeric_anchors = 0`
- `x_axis_samples = 0`
- `z_axis_samples = 0`
- `units_match`, `facing_convention_match`, `vertical_axis_match` are true
- `sync.applied = false`, `orientation_applied = false`
- `fallback = blocking_map_initial_placement`

SceneForge requires numeric anchor matches to confirm the coordinate frame. With zero anchors the
sync gate fails closed for both position and orientation, so a valid orientation-only turn is
also rejected.

Recommended future fix, not implemented yet and not to be added without approval: allow
orientation-only sync when units/facing/vertical checks pass, take-start `x/z` equal the Blocking
Map, and only `facing` changes; or reuse a previously verified frame-check token for the same
Blocking Map revision. Position changes with zero anchors should still be rejected.

Do not disable or weaken the sync gate as part of serialization work.

## Work log

### Semantic Compiler Input V4

- Added the five-block V4 package: `REFERENCE BINDINGS`, `WORLD LAYOUT`, `CHARACTER STAGING`,
  `SHOT COMPOSITIONS`, `APPEARANCE AND PERFORMANCE`.
- Connected it to the existing `PROMPT`; left `COMPILER_INPUT` and the other outputs unchanged.
- Removed per-frame `set`/`remove` logs, UUIDs, repeated static coordinates, rejected camera
  variants and duplicated generated WORLD SPATIAL RELATIONS.

### Semantic Compiler Input V4.1

- Added `spatial_relationships.py` for pure footprint, axis, camera-side, screen-interval and
  visible-surface-depth geometry. No new render pass and no new spatial engine.
- `WORLD LAYOUT` now states wall groups, parallel/perpendicular relations, face gaps, shorter wall
  segments and stable axis/cardinal descriptors with the authored name and picture.
- `CHARACTER STAGING` now states the nearest wall ahead, behind, left and right, the furniture
  footprint edge in the body frame, the nearest other character and the nearest footprint distance.
- `SHOT COMPOSITIONS` now states camera/furniture side relations, whether the furniture stands
  between camera and subject, the projected top-surface axis, visible architectural background,
  opening-depth ranges, 2D screen bounds and screen-interval relations.
- `render_context.descriptions(..., state_observer=...)` can pass compact buffer-derived extras
  computed from the buffers already in memory. Full ID/depth buffers are not retained.
- Visibility is split into raster-confirmed, proxy-confirmed, projected-unconfirmed and occluded.
  The single occlusion-off note no longer contradicts confirmed raster objects.
- World equipment order is stated once in `WORLD LAYOUT`; shot blocks keep only screen order.
- Repeated Storyboard sync reasons are aggregated into one statement for the affected characters.

### V4.1 defect fixes

- The projected furniture axis is ordered by camera depth before its screen direction is stated,
  and the visible part is clipped to the real frame. Fully off-frame axes are labelled as
  off-frame geometry, not visible edges.
- Wall-to-wall gaps use the minimum boundary distance between oriented footprints, with the
  matched wall and distance kept as one value.
- Wall descriptors keep orientation, role and room assignment separate. Room assignment is not
  inferred; descriptors are neutral orientation + long/short segment labels.
- Camera and subject positions are classified separately; a subject along a long side is no
  longer reported as an unrelated corner sector.
- The duplicated coordinate-frame warning was removed from `WORLD LAYOUT`; the compact
  `CHARACTER STAGING` statement is the only one.

### Spatial contradiction fixes

- Replaced centre-vector group facing with actual individual body relations.
- Added start-of-take scope to group statements.
- Added timed orientation intervals inside shots and actual per-shot body direction.
- Added explicit sync fallback notes for unapplied Storyboard changes.
- Split world equipment order from projected screen groups and made overlaps explicit.
- Reduced CHARACTER STAGING duplication: station, position and body are stated once.

### Perspective slider

- Added `PERSPECTIVE` to `SpatialDirectorRender`: 0-100, no degrees in the UI, default 31.25.
- Scale: `0` = FOV cap 30, tangent 1.00, barrel 0.00; `100` = FOV cap 110, tangent 1.15,
  barrel 0.03. Intermediate values are linear. The default is a 55-degree FOV cap.
- `projection_profile()` builds the profile; `analysis["projection"]` and every
  `frame["projection"]` carry it.
- Smart Camera placement respects the FOV cap through `_apply_correction`; the actual corrected
  camera is still what PREVIS, ID buffers, spatial analysis and `COMPILER_INPUT` use.
- All frame-derived poses go through `pose_from_frame()`. Do not construct `CameraPose` from a
  frame without passing the frame's tangent scale and barrel distortion.
- `PERSPECTIVE` is part of `PREVIS_RESULT`, `PREVIS_BASE` and `PREVIS_DESCRIPTION` cache keys.
- Added `web/spatial_director_render.js` with rectilinear and fisheye icons at the slider ends.
- `tests/test_perspective.py` covers endpoints, default, node input, cache key, frame/compiler
  propagation and the FOV cap.
- Full suite: 394 tests, only the five known external LAB-03 fixture failures.
- `analyze_scene()` without a `perspective` argument keeps the legacy full calibration for
  compatibility; the Render node always passes its slider value.

### Tests added

- Same-side pair facing each other along the furniture.
- Opposite sides with different body directions.
- Turn inside a shot.
- Orientation change between shots.
- Rotated furniture.
- Camera reversal.
- Overlapping and non-overlapping equipment screen spans.
- Unapplied Storyboard sync.
- Same-side camera and subject do not put the furniture between them.
- Wall descriptors with declared cardinal directions and picture binding.
- Overlapping screen ranges are not declared occlusion.
- Character rotation changes anatomical relations but not the standing position or centre
  distance; an oriented non-square footprint can still change its boundary distance.
- Rotated worktop projection and inverse depth-buffer sampling.

### Unified spatial fact store (this stage)

- `SpatialFactStore` now also memoizes world, architecture, staging, camera, screen and peripheral
  measurements under explicit keys. `facts_scope(store)` routes every unified measurement through
  one store for the duration of `serialize()` and of `peripheral_context()`; outside a scope the
  same functions measure directly, so tests and callers without a store are unchanged.
- `SpatialFact` carries an optional `uncertainty` field. Sampled visibility, sampled peripheral
  bodies, raster wall bounds, projected axes, screen intervals and proxy visibility state their
  evidence limits instead of presenting sampled or proxy values as exact.
- `analyze_frame()` now classifies `behind` and `near_clip` with `bounding_depth()`. `SCENE
  PROJECTION JSON`, `RENDERED SHOT COMPOSITION` and `SPATIAL_TEXT` read that same classification.
- `SPATIAL_TEXT` may now be edited (explicit exception). It states the near-clip/camera-plane
  distinction, but keeps its existing per-frame report format.
- `rendered_composition` and `peripheral_context` use the shared screen-region, frame-edge, depth
  band and virtual-frustum helpers instead of local copies. `shot_description` reads character
  bounds and depth from the shared frame state instead of re-scanning the ID mask.
- `tests/test_unified_invariance.py` checks joint scene/camera rotation and translation, arbitrary
  body directions, and every toggle combination preserves `CAMERA_JSON` and `PREVIS_FRAMES`.
- The Render node no longer calls `spatial_text()` itself. It calls
  `prepare_compiler_input(..., spatial=None)`, which builds `SPATIAL_TEXT` inside the compact
  `facts_scope`; the `SPATIAL_TEXT` output and the `[SPATIAL_TEXT]` block of `COMPILER_INPUT` are
  the same string from one formation.
- `tests/test_stage_cache.py` verifies that `spatial_text()` runs with the prepared
  `SpatialFactStore` active, that `COMPILER_INPUT` embeds the same text, and that V4 serialization
  reuses entries already resolved in that store.
- Full suite on the final tree: 460 tests, the same five external LAB-03 fixture failures as the
  baseline (`14 objects / 5 walls` and `no_placement` in the external packet), no new failures.
- Still incomplete: the projected worktop axis has a sampled deviation check, not a proven global
  error bound; some raster facts keep the honest `sampled pose; frame membership stored separately`
  scope instead of a single frame index.

### One entity, one description; unified numeric text

Uncommitted work on top of `3ce072a`:

- `_layer_lines()` emits one entry per entity per composition state. An object whose visible
  surface spans several depth bands is listed once under `SPANS MULTIPLE DEPTH ZONES` with its
  span and all measurements, not repeated in each band. Multi-zone characters are listed once
  too; single-zone entities keep the band sections.
- `rendered_composition` applies the same rule inside `RENDERED SHOT COMPOSITION`: a spanning
  entity appears once with `spans ...`, and the empty span group is omitted.
- V4 naming goes through the active `_registry()` names. `names_scope()` exposes the registry to
  `parent_name()`, so characters, furniture, walls and equipment keep the same unique identity in
  every block. `_architecture_background_lines()` now states the registry name first and the wall
  orientation only as a parenthesised property. `display_names.unique_labels()` is the shared
  suffix rule; see the EntityRegistry work below for the current single source of names.
  `SPATIAL_TEXT` and the rendered composition use the same `entity.label` produced by
  `scene_entities()`.
- `spatial_director/text_numbers.py` is the shared numeric text layer. `_num`, `_metres`, `_pct`
  and `_angle` delegate to it; `rendered_composition`, `composition` and `orientation` use the same
  functions. A nonzero value that would round to zero is written as a bound (`<0.01 m`,
  `<0.1%`); exact zero stays `0`. Ranges carry one unit (`1.93–3.63 m`).
- Raster coverage keeps sub-display precision so a nonzero area is not stored or printed as zero.
- Tests: `test_spatial_facts.py` 41, `test_rendered_composition.py` 9. New coverage includes
  spanning-object deduplication, duplicate character names, background wall identity, tiny body
  offsets, tiny visible percentages and rendered-composition zone deduplication.
- Full suite on the current tree: 467 tests, the same five external LAB-03 fixture failures as the
  baseline, no new failures.

### Unified entity registry

Uncommitted work on top of the one-entity stage:

- `spatial_director/display_names.py` now defines `EntityRegistry`. `from_scene()` reads the
  complete source scene in one canonical order (`scene_records()`), one entry per entity with the
  immutable source ID, one unique readable label, kind, reference binding, picture, position,
  size and orientation. The entry facts are what an ASCII Spatial Map will need; the map itself is
  not implemented.
- Naming rule: a unique authored name is kept; repeated names are numbered `(1)`, `(2)` in scene
  order; a pre-numbered name is un-numbered only when its bare form is also present; empty names
  fall back to a natural kind name with an ordinal. Different entities and different kinds are
  never merged, and duplicate source IDs keep separate `entries` with `label_for(id, occurrence)`.
- `analyze_scene()` builds the registry once from the full scene before any `scene_entities()`
  call and stores it in `analysis["entity_registry"]`. Visibility filtering, shot changes and
  peripheral angles do not rebuild it. `scene_entities(scene, notes, registry=None)` uses it;
  `Entity.key` stays the source ID and `Entity.name` stays the authored text. Moving per-frame
  entities are copies and keep the canonical `Entity.label`.
- `serialize()` / `_registry()` only select relevant entities and read names from the registry.
  `composition`, `rendered_composition`, `shot_description`, `orientation`, `scene_projection`,
  `peripheral_context`, `compiler.rendered_edit`, the unresolved-map sections and the V4 blocks
  all use the same readable label. Structured JSON keeps the source ID plus the canonical name.
- Occlusion records identify participants by source ID internally: `_occlusion_legacy()`,
  `ray_engine.occlusion()` and `sampled_box_visibility()` no longer store display text in the
  relation. Names are substituted when the text is written; `RENDERED SHOT COMPOSITION` states
  `occluded by "Name"` and the structured reports keep `occluders[].id/name`.
- `composition` numeric helpers and `orientation` use the shared `text_numbers` layer; the body
  screen-direction phrases come from one shared table.
- `tests/test_entity_registry.py` covers repeated names, the same name on different kinds,
  pre-numbered names, empty names, duplicate IDs, reference binding, identity across shots,
  movement, FULL SPATIAL CONTEXT and PERIPHERAL VISION, PROMPT/COMPILER_INPUT/SPATIAL_TEXT
  agreement, parent/wall/background/occluder names, and unchanged `CAMERA_JSON` and
  `PREVIS_FRAMES` under renaming.
- Full suite on the current tree: 482 tests, the same five external LAB-03 fixture failures as the
  baseline, no new failures.

### Spatial Symbolic Map (SSM 1.0)

- Added `spatial_director/ascii_map.py`. It formats the resolved analysis; it does not measure a
  new relation, re-project a frame or inspect the generated text.
- `build_symbol_registry()` assigns deterministic base36 codes (`W`, `D`, `A`, `V`, `O`, `L`, `P`,
  `C`) from the complete `EntityRegistry`, so codes survive shot changes, movement and visibility
  filtering. Door and window prefixes require an explicit `type` in the source record; an object
  name is never classified heuristically. Duplicate source IDs get separate codes and a warning.
- `ENTITY REGISTRY` lists the canonical label, kind, geometric centre, base, size, yaw and picture
  from the resolved `Entity`. Unresolved geometry stays registered with `GEOMETRY=unresolved` and
  is never placed in the grid. Cameras list shot, initial frame, time, position, look-at and
  vertical FOV, and are marked as non-physical.
- `WORLD MAP` is a square-cell XZ grid. It prefers 0.5 m cells, caps the grid at 64x64, enlarges
  the cell for large scenes and halves it for compact scenes. Footprint cells use true oriented
  intersection against the cell square (`rectangle_corners_xz()`, now public); rotated objects are
  not replaced by axis-aligned bounding boxes. Characters and the time-0 camera are position
  markers. Shared cells list every code with `+`.
- `RELATION GRAPH` reuses `_relationships()`, `wall_descriptors()`, `architecture_relations()`,
  `opening_wall_candidates()`, `station()`, `body_orientation()`, `anatomical_offset()` and the
  same parent candidates as `WORLD LAYOUT`/`CHARACTER STAGING`. It keeps ambiguous parents
  ambiguous and does not add `MOUNTED_ON`, `ATTACHED_TO` or `LOOKING_AT`.
- `SCREEN MAP` is built inside `_shot_block()` from `_frame_states()` and the stored screen bounds
  only. It separates raster-visible, depth-tested proxy, reference planes, peripheral, occluded,
  behind-camera, outside-view, unresolved and not-present entities; only raster, proxy and
  reference markers enter the 32x18 (aspect-adjusted) grid.
- `SpatialDirectorRender` exposes `ASCII SPATIAL MAP`, default OFF. The switch is part of the
  `PREVIS_RESULT` key only (appended when ON, so an OFF key is unchanged); `PREVIS_BASE` and
  `PREVIS_DESCRIPTION` stay shared, so toggling never re-renders, re-runs Smart Camera or rebuilds
  the composition.
- `_world_layout()` and `_character_staging()` now accept the already built `relations` and
  `staging` structures, so the normal text and the SSM are formatted from one fact set.
- Tests: `tests/test_ascii_map.py` covers deterministic base36 codes, per-row cell counts, rotated
  footprints, sub-cell objects, shared cells, door/window/opening/landmark prefixes, negative
  coordinates, large and compact scenes, arbitrary entity counts, identity across shots, movement,
  no false visibility, graph agreement, all toggle combinations, cache-key compatibility and
  identical `CAMERA_JSON`/`PREVIS_FRAMES`/`SPATIAL_TEXT`/`COMPILER_INPUT` with ASCII ON and OFF.
- Full suite on the current tree: 512 tests, the same five external LAB-03 fixture failures as the
  baseline, no new failures.
- `artifacts/ssm_example.txt` and `artifacts/ssm_example_block.txt` hold a generated example with
  every prefix and two shots.
