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

### Semantic Compiler V2.0

- Added `spatial_director/semantic_v2/`: typed fact registry, universal ontology, structured
  extraction from the Render analysis, content planner, validator, controlled language
  realizer, compilation manifest, restricted editor, protected six-field assembly, versioned
  JSON contract and end-to-end pipeline.
- `SpatialDirector Render` gained a trailing `SPATIAL_FACTS_JSON` output. Existing outputs keep
  their order and content. `SpatialDirector H3 Compiler` reuses its `prompt` input: a JSON
  contract runs V2.0, V4 text keeps the legacy `h3_compiler` path unchanged.
- Facts are extracted from `analysis`, `prepared['compact']` states and the shared
  `unified_spatial_facts` measurements, never from V4 prose. Each fact carries a typed value,
  coordinate frame, temporal scope, source and certainty.
- Screen order comes from interval relations; partial/nested/indeterminate intervals never
  produce a left-to-right order. Projected axis orientation and camera-space depth direction
  stay independent. Visible area comes from the raster (or an explicitly approximate proxy),
  not from the bounding box.
- Protected fragments have template ids, parameters, fact ids and checksums. A missing mandatory
  fact fails compilation. The editor accepts only structured non-spatial additions; invalid
  additions are diagnosed without changing the spatial prompt.
- Tests: `tests/test_semantic_v2.py` (typed contract, planner/validator regressions, the item 17
  matrix, property-generated values, renaming, ordering, mirrored composition, irrelevant-object
  invariance) and `tests/test_semantic_v2_integration.py` (Render -> contract -> six-field
  prompt). Existing legacy tests pass unchanged.

### Semantic Compiler V2 — content selection and aggregation

- `planner.py` now assigns every fact one functional role: `critical`, `compositional`,
  `supporting`, `redundant` or `technical`, with a reason. Mandatory means "needed to reproduce
  the scene", not "the predicate exists". Every critical and compositional fact must still be
  expressed directly or by an aggregate fragment; supporting, redundant and technical facts may
  stay in the JSON with a recorded reason.
- `realize.py` aggregates facts into thematic sentences: room extents and wall groups, the
  primary support and its world equipment order, station groups with end/edge distances and
  facing, nearest-neighbour pairs, camera, per-shot cast, composition, screen-order chains and
  timed changes. Screen order is never emitted as six pairwise relations; overlapping intervals
  split the chain and produce no false order.
- Full mathematical projections, clipped intersections, micro gaps between technical
  primitives, absolute world coordinates and unnamed sub-pixel elements are `technical` and do
  not enter the prompt. The typed facts remain unchanged in the contract.
- `manifest.py` records one status per fact (`direct`, `aggregated`, `redundant`, `technical`,
  `excluded`) with the fragment that expresses it. `Fragment.direct_fact_ids` separates a fact
  stated as its own clause from a fact folded into a group sentence.
- `validator.py` structurally validates the complete registry, including technical facts, so a
  malformed projection cannot escape validation by not being rendered.
- `author.py` reads the existing `[TAKE PROMPT]` block as authored performance: the summary and
  the per-shot direction. Quoted speech is removed from the direction when structured speech
  exists. Authored `Initial staging:` body directions that contradict the resolved take state are
  reported as diagnostics; the resolved state stays authoritative.
- Numbers use contextual precision: room scale 1 decimal, character and equipment distances 2
  decimals, screen intervals whole percent, times unchanged. A nonzero value never prints as 0.
- Tests: `tests/test_semantic_aggregation.py` (11 tests), the updated
  `tests/test_semantic_v2.py` (41) and `tests/test_semantic_v2_real_fixture.py` (8). The real
  node output equals the compiled prompt.
- Real LAB-03 contract: 11 299 -> 3 639 words, 116 -> 7 repeated sentence instances, no
  projection/gap/absolute-coordinate/pairwise-order statements. Full critical and compositional
  coverage with no missing facts. Report: `artifacts/semantic_v2_compaction_report.md`.
- Artifacts: `artifacts/lab03_h3_prompt_compact.txt`,
  `artifacts/lab03_h3_manifest_compact.json`, `artifacts/semantic_v2_compaction.py`.
- Do not reintroduce a second compiler path, a post-processing text shortener or a new node.
  Selection and aggregation happen on typed facts before language realization.

### Projected versus visible screen bounds (fix)

- `projected_bounds` is now a separate typed predicate. It keeps the complete mathematical
  projection, including coordinates outside [0, 1], and derives a separate clipped intersection
  with `intersects_frame`, `fully_inside`, `fully_outside` and `clipped_edges`. The source
  coordinates are never clipped in place.
- `screen_bounds` is restricted to `visible` and `approximate-visible` bounds inside [0, 1].
  Its left/right/top/bottom region is computed from those visible bounds, never from the full
  projection. Screen order/overlap uses only visible bounds.
- The realizer distinguishes the full projection, the confirmed/approximate visible surface and
  unconfirmed visibility (including projected reference planes). The validator rejects
  `bounds_type='projected'` inside `screen_bounds` and keeps validating projected facts.
- Legacy contracts that stored a full projection in `screen_bounds` with a projected bounds type,
  or with coordinates outside [0, 1] and no visible area, are upgraded on load to
  `projected_bounds`; source coordinates and fact ids are retained and the validator still runs.

### Resolved Cinematic Scene v1.0a (uncommitted)

- `SpatialDirector Render` has a trailing `RESOLVED_CINEMATIC_SCENE` output produced by
  `spatial_director/resolved_cinematic_scene.py`. It formats the existing analysis and fact
  contract; it does not re-project, re-render or add a compiler path.
- The card layout follows `reference/04_LAB03_Resolved_Cinematic_Scene_v1.0a.txt`: `[IDENTITY]`,
  `[WORLD]` (`ENVIRONMENT`, `ARCHITECTURE`, scene-derived `WORKSTATION`, `STAGING`), `[SHOTS]`
  (`CAMERA`, pipe-formatted `CAST`, `COMPOSITION`, `PERFORMANCE`, `CHANGES`) and `[AUDIO]`.
- `CAST` uses visible screen height, camera depth and anatomical/body direction per character,
  with off-frame characters kept as stations rather than visible cast. Camera and anchor sides
  are grouped; screen overlap never becomes depth ordering; transparent geometry stays
  transparent. Near-empty visible masks are reported without claiming an exit.
- Physical orientation, camera viewing angle and projected screen direction are stated under
  separate labels. Camera placement is resolved against the primary composition anchor, not
  only the nearest object; the camera-to-axis angle is explicitly a viewing angle, not an
  object tilt.
- `COMPOSITION` adds a qualitative screen layout (left/centre/right groups, screen-order and
  between relations for the primary support's equipment), a camera-line front/behind statement
  for station groups, and explicit "seen through" wording for transparent geometry.
- `ARCHITECTURE` separates the full spatial-map extent from the primary room extent, which is
  measured from the support centre to the nearest mapped boundary in each cardinal direction.
- Authored performance comes from the original take; non-spatial storyboard clauses fill the
  remaining intervals; structured speech remains authoritative. Explicit head actions keep
  their authored time. No reference number is inferred: `<Video N>`/`<Audio N>` require the
  optional `REFERENCE METADATA` input.
- A failed frame-state export retries from the registry alone; the registry-only scene keeps
  every fact-derived block and omits only frame-derived CHANGES. An empty RCS result is never
  served from `PREVIS_RESULT`, and a failed export is not cached. `previs_cache.VERSION` is
  bumped when the output shape changes.
- Regression fix: the screen-layout helper shadowed its own `label()` with a loop variable,
  raising `TypeError: 'str' object is not callable`; the Render node caught it and cached an
  empty RCS, so later runs kept returning the empty cached output. The helper is renamed, the
  cache refuses empty/short results, and failed exports are never cached.
- `tests/test_resolved_cinematic_scene.py` covers the reference layout, stable bindings, actual
  frame cuts, same/opposite workstation sides, Niza behind the table in Shot 4, the transparent
  chamber, exact speech, the authored head turn, missing data, metadata roles, the no-exit
  guard and determinism. `artifacts/lab03_rcs.txt` is a fresh Render; see
  `artifacts/lab03_rcs_verification.md` for state evidence and limits.

### SpatialDirector Aligned Previs (uncommitted)

- Added `spatial_director/aligned_previs.py` and its node `SpatialDirectorAlignedPrevis`
  (`SpatialDirector` category). It is a drop-in alternative to the stock
  `MiniMaxH3ReferenceToVideo`: same inputs, same two outputs (`positive`, `latent`), plus
  `ALIGNED PREVIS` (default ON) and `PREVIS VIDEO INDEX` (default 1 = `<Video 1>`).
- ALIGNED PREVIS OFF calls the stock node and changes nothing. ON packs the selected reference
  video as a MiniMax H3 *video* reference block whose latent geometry equals the target video
  latent, so the stock `PackedLayout` gives the control tokens the same spatial RoPE
  coordinates as the target tokens and a constant positive time offset. That is LynnReal Omni
  2's `aligned-video`; the idea and the invariants come from
  `lynnreal-omni/model/conditioning.py` (`aligned_pixels()`, `aligned_rope_offsets()`). It is an
  independent implementation: nothing from LynnReal is copied, no Diffusers, no extra
  environment, and `comfy_extras/nodes_minimax_h3.py` / `comfy/ldm/minimax/model.py` are
  untouched.
- Temporal alignment uses the installed `_empty_av_latent()` / `temporal_shape()` grid: the
  previs is trimmed or padded with its last frame to the exact 17k+5 target frame count, never
  time-stretched, never reordered, never re-cut. Padding beyond one 17-frame block is an error.
- Spatial alignment resizes the whole previs to the generation resolution with bilinear
  antialias, no crop, no letterbox, colour untouched. An aspect difference above 5% warns;
  above 35% it is an error. The stock independent canvas adaptation of the reference node stays
  for every other reference, including other reference videos.
- One VAE encode per run, at the target resolution, on a preallocated buffer filled in 8-frame
  chunks. The latent is verified against the target (`[B, 24, T, H/16, W/16]`) before use. A
  soundtrack on the control video is a configuration error; reference audio and audio
  generation are otherwise unchanged. Qwen keeps the stock 2 fps sampling, taken from the same
  aligned sequence.
- `verify_aligned_packing()` builds the real `PackedLayout` with the same arguments
  `MiniMaxH3.extra_conds()` uses and checks: control and target position shapes, identical
  spatial columns, constant positive time delta, `img_update=False` for every control row and
  `True` for every target row, contiguous and non-overlapping control rows, `_cond_latents`
  row counts against the packed conditioning rows, and the stock audio row structure.
  `tests/test_aligned_previs.py` also asserts that `MiniMaxH3.extra_conds()` itself returns the
  same layout. The console report is the documented
  `[SpatialDirector Aligned Previs]` block.
- `tests/test_aligned_previs.py`: 39 tests - OFF equals the stock node, the 240 -> 243 frame /
  72 latent grid, last-frame padding without moving the edit, matching control and target latent
  shapes, spatial RoPE equality, constant offset, preserved image/video/audio references, no
  duplicated control video, unchanged prompt, scene-agnostic packing, repeat-run invariance,
  registration through the pack entrypoint, and the installed ComfyUI API contract.
- Full suite: 768 tests, 13 failures and 1 error that reproduce without this module (the five
  external LAB-03 fixture failures plus the on-going RCS/`h3_compiler` work), no new failures.
- Not verified: no generation has been run, so spatial effectiveness is not claimed. A short
  technical generation on the user's MiniMax H3 workflow and a visual comparison are still
  required.

### Resolved Cinematic Scene v2.0

- `spatial_facts.py` now exposes `SpatialContextBlocks`, `spatial_context_blocks()` and
  `serialize_with_blocks()`. The five V4 sections (`REFERENCE BINDINGS`, `WORLD LAYOUT`,
  `CHARACTER STAGING`, the symbolic map and `SHOT COMPOSITIONS`) are formed once inside the
  existing `facts_scope` / `names_scope`; `PROMPT` joins them with speech and appearance exactly
  as before. All four `full_spatial_context` / `ascii_spatial_map` combinations were checked
  byte-identical against the previous module.
- `RESOLVED_CINEMATIC_SCENE` is now v2.0. It keeps `[IDENTITY]`, `[WORLD]`, `[SHOTS]` and
  `[AUDIO]/[/AUDIO]` as the readable layer, then appends `[SPATIAL CONTEXT]` after `[/AUDIO]`
  so `director_compiler/rcs_adapter.py` keeps parsing the same boundaries. The detailed layer
  reuses the shared sections: full `ENTITY REGISTRY`, `WORLD MAP`, `RELATION GRAPH`, per-shot
  `SCREEN MAP` and camera keyframes.
- `serialize(..., spatial_context=...)` is an internal Python parameter, not a node input. RCS
  always uses `full=True, ascii_spatial_map=True`, independent of the PROMPT switches. When the
  PROMPT already uses that configuration the node reuses the same blocks instead of
  serializing twice.
- `author.likeness()` now finds `<Picture N>:` definitions with `re.finditer`, so several
  definitions on one line and multiline descriptions keep their own text. Plain `<Picture N>`
  mentions are not definitions, and a conflicting later definition is kept separately instead
  of silently replacing the first.
- The RCS replaces the serializer's fixed `Video 1` label with the verified assignment state
  (`unassigned` when no number is supplied). `Video 1` is no longer asserted unconditionally.
- `[CAMERA KEYFRAMES]` reads `rendered_edit(analysis)['shots']` after Smart Camera correction:
  one pose for a static shot, resolved keyframes and times for a moving one, plus the active
  projection profile.
- `CONTEXT STATUS: COMPLETE` when the shared blocks are present. The registry-only fallback is
  marked `CONTEXT STATUS: INCOMPLETE` and is not cached as a full export. `RCS_VERSION` is part
  of the final-result cache key.
- `tests/test_rcs_v2.py` covers one-line and multiline Picture definitions, Picture/Subject
  independence, conflicting definitions, maps present when PROMPT ASCII is off, full registry
  with `full_spatial_context=False`, block reuse, determinism, `parse_rcs()` compatibility and
  the incomplete fallback cache rule.
- LAB-03 artifact: `artifacts/LAB03_RESOLVED_CINEMATIC_SCENE_v2.txt`; report:
  `artifacts/LAB03_RCS_V2_REPORT.md`. Focused suite 269 tests pass; full discovery has only the
  known external fixture failures and the H3 subprocess path error.

### Resolved Cinematic Scene v2.1 — compact Context-IR

- `RESOLVED_CINEMATIC_SCENE` is now v2.1. The output is a compact Context-IR: one canonical
  record per resolved fact group, written once and addressable by `record_id` / `fact_id` /
  `shot_id` / `entity_id`. The readable card and the separate `[SPATIAL CONTEXT]` layer are
  gone; their unique content lives in the records.
- `spatial_director/rcs_context_ir.py` formats the already resolved data. It does not project,
  render, re-decide visibility or parse prose. `spatial_director/resolved_cinematic_scene.py`
  now splits into `PreparedScene` / `_prepare()` (shared, resolved once) and
  `_serialize_v20()` (the published card, kept as the byte-identical regression reference) plus
  `serialize(..., version=...)`. `serialize()` defaults to v2.1; `version='2.0'` still returns
  the old text.
- Sections: `CONTEXT HEADER`, `IDENTITY`, `REFERENCE MANIFEST`, `ENTITY REGISTRY`, `WORLD MAP`,
  `RELATION GRAPH`, `WORLD LAYOUT`, `CHARACTER STAGING`, `SHOTS`, `AUDIO`,
  `DATA LIMITATIONS`. `[IDENTITY]`, `[WORLD]`-free `SHOT` cards and `[AUDIO]` keep the syntax
  `director_compiler/rcs_adapter.py` requires (`Label | <Picture n> | <Subject n> | …`,
  `SHOT NN | start–end s | frames a–b`, `CAMERA:`, `CAST`, `COMPOSITION:`, `CHANGES:`,
  `A1 | Speaker: …`), so `parse_rcs()` reads v2.1 unchanged.
- Header: `SCHEMA`, `RCS_VERSION`, `REGISTRY_SHA256`, `CONTEXT_SHA256`,
  `CONTEXT STATUS: COMPLETE`, `SCENE` counts, `COVERAGE`, `AUTHORITY`, `IDENTITY SPACES`,
  `UNITS`. `REGISTRY_SHA256` is the digest of the exact registry used; `CONTEXT_SHA256` is the
  digest of the normalised Context-IR (section text plus record identifiers) and never of its
  own field. Both change when one resolved measurement changes.
- `LOCK` marks a protected record. `protected` means "must not be changed arbitrarily", not
  "must be repeated verbatim in the final H3 prompt". No separate protected list exists.
- Coverage is computed from the fact ids each record declares:
  `DIRECT` / `EQUIVALENT` / `DUPLICATE` / `UNAVAILABLE` / `UNRESOLVED` / `NOT_MAPPED`. LAB-03:
  820 facts, `DIRECT=564 EQUIVALENT=256`, `NOT_MAPPED=0`. An `UNMAPPED` line is written into
  the document whenever the count is not zero. V4-only material (camera keyframes, projected
  axis, body parts, background ray, opening planes, peripheral positions) is carried as
  records whose payload names its real origin; it never gets an invented fact id.
- Defects fixed: the `set.intersection` exclusive-visibility claim is now intersection **and**
  union (`VISIBILITY_SCOPE`, with the claim withheld when frame states are missing); screen
  order is never called unchanged because no character moved; authored sentences naming an
  unconfirmed character stay verbatim with `AUTHOR_CONFLICT` and
  `UNRESOLVED AUTHOR INTENT, not a resolved spatial instruction`; cast and offscreen both read
  the resolved `VISIBILITY` fact so one character has one state; `ADJACENT_CENTRES` and the
  camera/footprint side groups are sorted so the hashes are stable across `PYTHONHASHSEED`.
- Duplicates removed (all proven duplicates, see the report): the readable `SHOTS` narrative,
  the `WORLD` `ARCHITECTURE`/`STAGING` restatement, `[CAMERA KEYFRAMES]`, per-cast station,
  per-shot speech text, per-shot disclaimers, screen-map object names, `NEAR_WALL` vs
  `DISTANCE`/`CONTACT` for the same gap, and repeated `obj_<hash>` source ids.
- `ascii_map.serialize_world_map(..., compact=True)` and `serialize_screen_map(..., compact=True)`
  add a run-length `.<n>` empty-cell notation and drop the `code=Name` duplication. Default is
  off, so the V4 `PROMPT` maps are byte-identical. Grid size, cells and classification are
  unchanged.
- `nodes.py` passes `peripheral`, `report_object_occlusion` and `peripheral_vision` to
  `serialize` and keeps the ninth output, `define_schema()` and the existing caches.
  `RCS_VERSION` remains part of the final-result cache key; the incomplete fallback is still
  marked and never cached as complete.
- `director_compiler/rcs_adapter.py` gained `RcsContextRecord`, `parse_context_records()` and
  `context_header()`. `ResolvedSceneCard` carries `records` and `context_header`; v1.x/v2.0
  cards are read exactly as before. Cast lines keep their record id at the end so the readable
  `Label | <Subject n> | Picture n` prefix stays intact.
- `tests/test_rcs_v21.py` (31 tests) covers determinism, hash sensitivity, no second spatial
  layer, registry completeness, binding uniqueness, the three identifier spaces, both maps,
  multiple rooms/anchors, no furniture/walls, no characters, several characters, moving camera,
  moving character, partial appearance, camera motion versus screen order, a speech event across
  a cut, conflicting author intent, unresolved state, disabled switches, Director Compiler
  compatibility, the other eight outputs, `PREVIS_FRAMES` identity and the incomplete fallback.
  `tests/test_rcs_v2.py` and `tests/test_resolved_cinematic_scene.py` now target the v2.1 card
  and the preserved v2.0 renderer respectively.
- LAB-03: v2.0 122 824 chars / 20 686 words / 36 025 tokens → v2.1 53 515 chars / 7 618 words /
  20 934 tokens (2.29x fewer characters, 1.72x fewer tokens); 820 facts, 248 records,
  230 protected, `NOT_MAPPED=0`. Serialization 1.08 s. Full suite 857 tests, 6 failures and
  1 error, all pre-existing (external LAB-03 fixtures + H3 subprocess). Artifacts:
  `artifacts/LAB03_RESOLVED_CINEMATIC_SCENE_v2.1.txt`, `artifacts/LAB03_RCS_V21_REPORT.md`,
  `artifacts/LAB03_RCS_V21_STATS.json`, `artifacts/run_rcs_v21.py`,
  `artifacts/verify_rcs_v20.py`, `artifacts/render_once.py`.
