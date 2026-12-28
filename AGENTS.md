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

### Protected placeholders (Director Compiler mode 2)

- `spatial_director/director_compiler/placeholders.py` adds the protected fragment registry.
  `ProtectedFragment` carries `token`, `section`, `shot_id`, `entity_ids`, `fact_ids`,
  `record_ids`, `text`, `required` and a SHA-256 computed with `contracts.canonical_json`. It is
  not a second fact registry: fragments are formatted from the typed `FactRegistry`, the parsed
  RCS v2.1 card and the frozen `DirectorPacket`.
- Tokens: `{{SD:WORLD:LAYOUT}}`, `{{SD:WORLD:STAGING}}`, `{{SD:SHOT_NN:CAMERA}}`,
  `{{SD:SHOT_NN:CAST}}`, `{{SD:SHOT_NN:COMPOSITION}}`, `{{SD:SPEECH:AN}}`. The count follows the
  take; nothing is tied to four characters, four shots or one spoken line.
- Fragment text is natural English, not Context-IR. Camera timing, position, look direction,
  movement, elevation, FOV and furniture-axis relation come from `camera_relation` /
  `camera_move`; cast identity, Subject/Picture, screen region, view, depth, occlusion and crop
  come from the per-shot facts; composition lists visible equipment, proxy-only geometry,
  occlusion and projected axes; staging reuses the resolved station/orientation/distance
  sentences with `<Subject n>, <Picture n>` attached at first mention; speech is the exact
  `<d>[language] text</d>` line with speaker, addressee and interval.
- World directions are derived from resolved station facts (a west/east pair gives the east
  axis, a north/south pair gives the south axis), never assumed. Non-Latin authored names are
  described by kind and recorded as a limitation instead of being translated.
- RCS v2.1 risk handling: self-referential wall distances, containment and near-wall records
  with non-Latin names, missing body-part facts and whole-degree FOV are dropped or stated as
  limitations; unreliable records never become protected truth.
- `SpatialDirectorDirectorInput` gained `MODE` (`DIRECTOR PERFORMANCE` default,
  `PROTECTED PLACEHOLDERS`). In the new mode `DIRECTOR_REQUEST` carries the complete RCS once,
  the token list with scope and purpose, the draft contract and the packet id.
  `DIRECTOR_PACKET` becomes `spatialdirector.protected_packet/1` with the fragments, hashes and
  placement scope, and is still not sent to a language model.
- `build_placeholder_packet()` proves both sources come from one Render: take, frame membership,
  identities, shots and speech are cross-checked by `parse_rcs`, and the RCS `SCENE | entities/
  characters/shots/facts/speech_events` counts must equal the parsed registry. A mismatch stops
  the compilation.
- `SpatialDirectorDirectorCompiler` detects the mode from the packet schema. The published path
  (`validate_performance` -> `assemble_h3`) is unchanged. The new path is
  `load_protected_packet` -> `parse_placeholder_draft` -> `validate_placeholder_usage` ->
  `expand_placeholders` -> `validate_expanded_prompt`.
- Validation rejects: a wrong packet id, a damaged packet body or fragment checksum, an unknown
  token, a duplicated token, a token in a foreign shot, a reordered or extended shot list, any
  `<Subject n>` / `<Picture n>` / `<Video n>` written by the model, quoted dialogue, reproduced
  dialogue, character names, measurements, motion, body-orientation changes and spatial
  relations. Only the world tokens may be recovered automatically, because their canonical
  position is unique; every other missing token stops the compilation.
- Substitution is one pass over the recognised tokens with a scope check. A line that crosses a
  cut is written once, in the shot where it starts; later shots get the canonical continuation
  sentence without the dialogue tag.
- Final assembly reuses `HEADINGS` and the programmatic `subject_definitions`. The prompt carries
  no tokens, fact ids, record ids, `LOCK`, ASCII maps, JSON or diagnostics.
- `rcs_adapter` now strips the trailing `| CODE=...` from a v2.1 `Addressee:` line, which the
  real card writes; without it a v2.1 take could not resolve its addressee.
- Tests: `tests/test_protected_placeholders.py` (23) and five protected-mode node tests in
  `tests/test_director_compiler_nodes.py` cover substitution, missing / unknown / duplicated
  tokens, a foreign-shot camera, Subject/Picture and speaker substitution, a line across a cut,
  packet-id mismatch, packet damage, determinism, technical-identifier absence, the published
  mode, unchanged Render outputs, no second render, surviving artistic text, source mismatch and
  the node mode switch. Fixture: `fixtures/protected_lab03_rcs_v21.txt` with the matching
  `fixtures/director_spatial_facts.json`.
- LAB-03: 15 fragments (2 world, 12 shot, 1 speech), 667/820 facts carried (81.3%), 248 RCS
  records, 14 fragments with record ids. Prompt 17 702 characters / 3 081 words. Full suite
  885 tests, the same 6 failures and 1 error as the v2.1 baseline. Artifacts:
  `artifacts/LAB03_PROTECTED_REQUEST.txt`, `artifacts/LAB03_PROTECTED_PACKET.json`,
  `artifacts/LAB03_PLACEHOLDER_DRAFT.json`, `artifacts/LAB03_PROTECTED_H3_PROMPT.txt`,
  `artifacts/LAB03_PROTECTED_DIAGNOSTICS.json`, `artifacts/run_protected_placeholders.py`.
- Not done on purpose: MiniMax H3 was not run, the Writer and Auditor SKILLs were not rewritten,
  and RCS, the mathematical core and Aligned Previs are untouched.

### Semantic Fact Contract (stage 3)

- Added `spatial_director/semantic_v2/prompt_contract.py`: `PromptObligation`,
  `PromptContract`, `build_prompt_contract()`, `validate_prompt_contract()`,
  `serialize_prompt_contract()`, the group `fact_query` expander (`query_facts`,
  `obligation_facts`), the packet envelope (`dump_semantic_packet`,
  `load_semantic_packet`) and the audit format (`AuditFinding`,
  `parse_audit_findings`, `validate_audit_findings`). It formats already resolved data
  and never measures, projects, renders or calls a model.
- `planner.py` gained `plan_contract_facts()` / `ContractPlan`, a second selection
  policy used only by the contract: critical and compositional facts are kept, absolute
  coordinates, full projections, micro-gaps and unresolved facts become `CONTEXT_ONLY`,
  and identity/reference of every named entity plus the occlusion, crop, bounds, area,
  depth and view of graph-decisive entities are promoted. `plan_facts()` and the
  existing compilers are unchanged; `PRIMARY_LIMIT`/`PRIMARY_AREA_PCT` are not used as
  exclusion gates.
- Obligations carry fact ids, record ids, shot, entities, category, one of
  EXACT/SEMANTIC/CONTEXT_ONLY, the measurement kind, unit, coordinate frame, temporal
  scope, the local Subject/Picture binding and a one-clause requirement. Values stay in
  the registry and the RCS; group obligations address their facts with an explicit
  `predicate=…;shot=…;category=…` query restricted to their own entities.
- `SpatialDirector Director Input` gained the `SEMANTIC CONTRACT` mode: the same two
  Render outputs produce `DIRECTOR_REQUEST` (RCS once + compact contract + context id +
  verification rules + audit contract) and a `spatialdirector.semantic_contract_packet/1`
  packet. `build_semantic_packet()` refuses a pair whose RCS `REGISTRY_SHA256` differs
  from the registry digest; `build_contract_from_sources(..., allow_registry_mismatch=True)`
  is the documented archive export that records the mismatch instead.
- `SpatialDirector Director Compiler` detects the semantic packet, verifies it, checks
  only the formal shape (six fields, no leftover tokens, no internal ids) and passes the
  draft through unchanged with `semantic_status: NOT VERIFIED PROGRAMMATICALLY`. The
  forward and backward semantic audit stays with the existing DeepSeek Auditor.
- LAB-03 (archived pair): 820 facts, 246 obligations (30 EXACT, 182 SEMANTIC,
  34 CONTEXT_ONLY), 367 required facts with 0 unmapped, 154 records referenced, 13
  unresolved sources, 4 author conflicts (R159, R192, R194, R242), 8 performance
  obligations, 58/44/34/48 obligations per shot. Contract 65 439 characters / 7 829
  words; 53.0% of it is requirement text, the rest is identifiers. Request 126 947
  characters with the RCS exactly once. The archived RCS and facts are **not**
  hash-matched (`fda17f…` vs `00688e…`): counts and structural checks agree, the pairing
  does not, and both the contract header and the report say so.
- Defects the previous protected prompt actually had, now addressed: nine anonymous
  `piece of equipment` labels (identity table), optical-axis depth written as "distance
  from the camera" (measurement kinds kept apart, plus a separate eye-distance
  obligation), mutual screen order collapsed into "centre of the frame" (per-shot order
  and overlap obligations), and Irma's re-entry at 5.625 s lost (timed visibility
  obligation).
- Tests: `tests/test_prompt_contract.py` (42) plus the semantic-mode node tests in
  `tests/test_director_compiler_nodes.py`. Synthetic takes cover no furniture, no
  characters, open space, two parallel walls, six characters, a moving camera,
  per-shot occlusion, a non-Latin name, a 0.05% occluder and query scoping.
- Test results on the final tree: the 42 contract tests pass in both interpreters; a
  112-test bundled-Python node batch is green except for one order-sensitive Render
  determinism test that passes in isolation and in its own class (pre-existing timing
  sensitivity, Render path untouched); full discovery with the system interpreter is
  826 tests, 5 failures and 17 import errors, the 5 failures being the documented
  external LAB-03 fixture mismatches and the 17 errors being missing `comfy_api`.
- Artifacts: `artifacts/LAB03_SEMANTIC_FACT_CONTRACT.txt`,
  `artifacts/LAB03_SEMANTIC_DIRECTOR_REQUEST.txt`,
  `artifacts/LAB03_SEMANTIC_CONTRACT_DIAGNOSTICS.json`,
  `artifacts/LAB03_SEMANTIC_CONTRACT_REPORT.md`, `artifacts/run_semantic_contract.py`.
- Not done on purpose: no semantic judgement of free text, no Compiler/Auditor SKILL
  rewrite, no MiniMax H3 run, no new node, no change to the mathematical core, the
  previs or the RCS v2.1 text.

### Semantic Fact Contract — registry integrity, exact traceability, dual representation

- Root cause of `REGISTRY_MISMATCH`: the RCS header hashed `PreparedScene.registry`, i.e. the
  card-local copy after `_english_entities()` relabeled names and `_rcs_speech()` re-resolved
  speech. `SPATIAL_FACTS_JSON` hashed the source registry. Both described one Render; they were
  different registries. Proof: digesting `_prepare(fixture_registry).registry` reproduces the old
  RCS hash `fda17f32…`, digesting the fixture registry gives `00688eec…`. The archive was never a
  stale pair.
- Added `spatial_director/semantic_v2/registry_digest.py` (`canonical_json_bytes`,
  `payload_sha256`, `registry_snapshot`, `registry_sha256`, `verify_registry`). It is the only
  hashing implementation; `contract.digest`, `contract_from_registry`, `pipeline.digest`,
  `prompt_contract.registry_digest` and the RCS header delegate to it. Arrays keep their order and
  values are not rounded: a reordering or one changed number changes the digest.
- The Render node forms one snapshot (`registry_snapshot(registry)`), wraps that exact payload in
  `SPATIAL_FACTS_JSON` (`contract_from_snapshot`) and passes it to
  `resolved_cinematic_scene.serialize(..., registry_snapshot=...)`. The RCS header declares the
  snapshot digest, never the digest of its relabeled copy. `_prepare()` keeps the snapshot on
  `PreparedScene` and `_assert_same_source()` refuses a card whose facts, shot records or entity
  geometry differ from the snapshot (labels and re-resolved speech may differ).
- Consumers hash the registry body they actually received (`parse_contract(...).payload`) and
  compare it with the RCS `REGISTRY_SHA256`; the two compared values never come from one argument.
  A changed value fails as `REGISTRY_MISMATCH`; a damaged contract checksum fails even earlier.
- Exact provenance: `_Index.add()` now writes ` | F=…` into every RCS record that carries facts
  (212 of 248 LAB-03 records). `prompt_contract.build_fact_record_index()` /
  `resolve_record_ids()` build `fact id -> record ids` from those lists; `_Builder._add()` cites
  only records that name its own facts and builds `source_path` from the resolved links. No record
  is guessed from a name, category or shot number. Facts that no addressable record names are
  counted (`record_links_unresolved`, limitation text) and left empty instead of being
  approximated. The wall record now also carries its orientation facts, the topology record the
  wall alignments, and the near-wall record its contact fact.
- O192: `f_0650` (NEAR_CLIP→OUTSIDE at 5.000 s) and `f_0651` (OUTSIDE→VISIBLE at 5.625 s) now
  resolve to exactly `R197` and `R198`, not to the whole shot-3 record set.
- `spatial_director/semantic_v2/compact_contract.py` adds the COMPACT presentation of the same
  obligations (`serialize_compact_contract`, `serialize_contract_compact`,
  `compact_contract_stats`). It groups by shot/category/mode, keeps every obligation id and the
  complete requirement verbatim, keeps the measurement kind (and any unit/frame/scope/Subject/
  Picture whose meaning the requirement does not already state) and addresses facts, records and
  source paths through the FULL contract id. FULL stays the only source of obligations and
  provenance. It is not a second contract and never rewrites text.
- `director_compiler.build_semantic_request()` now sends the COMPACT text to both DeepSeek stages
  with `semantic_fact_contract_form: COMPACT`, `full_contract_sha256` and `registry_sha256`. The
  request carries source data only: no `task`, no verification or audit rules, no writing rules,
  no compiler/auditor text, no SKILL. The same applies to the default and protected-placeholder
  request builders: their instructional `task`/`output_contract` prose and example were replaced
  by a machine-readable `response_schema` (field names and schema id only). The packet still
  carries the FULL contract for validation and tracing.
- The FULL and COMPACT serializations contain no writing rules either: the `RULES`, `FIELDS` and
  `SECTIONS` header lines and the compact rule preamble were removed. Verification modes remain
  as the data field `verification_mode` in group headers and obligations.
- Determinism: `_principals()` no longer iterates the `support_children` set, which used to swap
  equal-frame objects across processes. Contract and compact text are now identical under
  different `PYTHONHASHSEED` values.
- LAB-03 consistent package (`artifacts/run_consistent_package.py`, one Render):
  RCS and SPATIAL_FACTS_JSON both `00688eec02c4fd36…`; 41/4/4/820/1; 248 records; 246 obligations
  (30 EXACT / 182 SEMANTIC / 34 CONTEXT_ONLY); 367 required facts; 0 unmapped. FULL 64 988 chars /
  7 749 words, COMPACT 43 000 chars / 6 022 words (34 % fewer chars, 22 % fewer words), request
  108 501 chars (was 126 947). The requirement text alone is 34 663 chars, so the stated 33 000
  target cannot be reached without shortening or dropping requirements; compact overhead is
  8 337 chars of ids, group headers and non-redundant metadata.
- Traceability result: 234 obligations cite exact records, 12 are declared unresolved: 5 identity
  groups and 6 absolute-position groups that the RCS expresses only in the non-record ENTITY
  REGISTRY table, and 1 body direction carried by the RELATION GRAPH. No false Fact→Record link
  exists; `validate_prompt_contract()` rejects a cited record that shares no fact.
- Tests: `tests/test_registry_digest.py` (13) and `tests/test_compact_contract.py` (13) cover
  digest determinism, key-order independence, array-order sensitivity, one-value tamper detection,
  independent consumer verification, the relabeling root cause, the old archive still being
  refused, compact obligation/mode/requirement preservation, FULL-id addressability, O192,
  false-link rejection and cross-seed determinism.
- Results: 866 tests, 5 failures, 15 errors, 65 skipped with the system interpreter; the 5
  failures are the documented external LAB-03 fixtures (`16 objects / 0 walls`, `no_placement`)
  and all 15 errors are missing `comfy_api` / `comfy` / `node_helpers`. Bundled-Python node batch
  (contract, RCS v2.1/v2.0, ASCII map, perspective, stage cache, unified invariance, protected
  placeholders, Director Compiler): 251 tests, one known order-sensitive previs determinism
  failure that passes in isolation; the focused final batch is 132 tests pass.
- Artifacts: `LAB03_RCS_v21_CONSISTENT.txt`, `LAB03_SPATIAL_FACTS_CONSISTENT.json`,
  `LAB03_SEMANTIC_FACT_CONTRACT.txt`, `LAB03_SEMANTIC_FACT_CONTRACT_COMPACT.txt`,
  `LAB03_SEMANTIC_DIRECTOR_REQUEST.txt`, `LAB03_SEMANTIC_CONTRACT_DIAGNOSTICS.json`,
  `LAB03_SEMANTIC_CONTRACT_STATS.json`, `LAB03_SEMANTIC_CONTRACT_REPORT_v2.md`,
  `full_tests_after.log`, `node_tests_after.log`. The old archive pair is untouched and still
  reports its mismatch.

### Final Validation Gate + Mechanical Repair (uncommitted)

- Added `spatial_director/director_compiler/final_validation.py`. It formats no new scene
  text: it checks the finished six-field prompt against the canonical packet and repairs only
  values that the packet proves.
- `SpatialDirectorDirectorCompiler` detects a finished six-field answer in the default mode
  (`looks_like_final_prompt`) and runs the gate instead of the structured assembly. The
  structured performance path is unchanged. The semantic-contract path now runs the same gate
  instead of the old shape-only pass-through and raises `DirectorError` on an unrepaired
  critical violation.
- Canonical context is read from `DirectorPacket`, `PlaceholderPacket` or the semantic
  `PromptContract`. The contract parser reads the programmatically generated identity,
  reference-binding, speech and shot-boundary obligations; an unreadable record is reported as
  UNVERIFIED, never guessed. No new packet field and no change to either DeepSeek request.
- Checks: exact six-field structure and order, Markdown/JSON/service-identifier exclusion,
  task-type vocabulary and assigned references, visual/audio retention vocabulary, Subject /
  Picture / Video manifest membership, nine-image limit, Subject-name-Picture continuity,
  `[Shot N]` sequence and count, `MM:SS.mmm` cut times against the Shot Contract, dialogue tag
  pairing, exact words/language, speaker and addressee, voice-ID ownership and stability, a
  line across a cut (`<scenetrans>`), `<cutoff>`, duplicated or unauthorized lines, duplicate
  speech in `overall_soundscape`, and an explicit end of the last spoken line.
- Repairs: BOM/fence/preamble/Markdown removal, heading aliases, missing task-type prefix,
  canonical dialogue words and language, a repeated identical line, a voice ID moved from the
  listener to the speaker (or inserted when missing), voice-number normalization to the
  first-spoken order, retention voice tags, cut-time and first-shot-timecode normalization,
  and the factual end-of-speech statement. Every repair is local; no character, geometry,
  composition, camera, architecture, style or authored action is rewritten.
- Voice order follows the existing convention (`semantic_v2/assembly.py`,
  `h3_compiler/candidate.py`): `(S1)` is the first spoken event, not `<Subject 1>`.
- Tests: `tests/test_final_validation.py` (45) covers a byte-identical correct prompt,
  listener-bound voice repair, speaker identity, dialogue restoration, several speakers,
  identical lines by different characters, an ambiguous line blocking compilation, a line
  across a cut, structure/task/retention/montage/reference failures, artistic-text
  preservation, determinism and idempotency. `tests/test_director_compiler_nodes.py` adds a
  finished-prompt node case and now expects leaked identifiers to raise.
- LAB-03 smoke check on `fixtures/protected_lab03_rcs_v21.txt`: a hand-written conformant
  prompt passes unchanged; the reported `Irma speaks to <Subject 2> Chara (S1)` defect is
  repaired to `<Subject 3> (S1) Irma speaks to <Subject 2> Chara` and stays stable on rerun.
- Full suite on this tree: 912 tests, the same 5 external LAB-03 fixture failures and 15
  import errors as the baseline, 66 skipped. Bundled-Python director batch: 234 pass.
- Limitations: PASS is a formal result, not a proof of spatial or artistic correctness. Audio
  reference numbers are not confirmed physically attached because the packet carries no audio
  assignment. A Subject introduced by the prompt for an object that the manifest does not
  assign is rejected, not accepted. Voice ownership of a pronoun-only attribution stays
  UNVERIFIED. The gate does not absorb the forward/backward semantic audit, which still
  belongs to the existing DeepSeek Auditor.

### Cinematic Keyframes (uncommitted)

- Added `spatial_director/cinematic_keyframes/` with three nodes in the `SpatialDirector`
  category: `SpatialDirectorShotLibrary`, `SpatialDirectorKeyframeResolver`,
  `SpatialDirectorCinematicKeyframeControl`. Registered through the existing root
  `__init__.py` / `get_node_list()`; no existing input, output or order changed.
- `library.py` is the persistent store: `ComfyUI/input/SpatialDirector/shot_libraries/<LIB>/`
  with `manifest.json`, `images/`, `thumbnails/`. Stable card UUID, never-reused `K01` codes,
  content sha256, revision counter, per-library lock, atomic temp-file + `os.replace()` writes
  and a `SPATIALDIRECTOR_SHOT_LIBRARY_ROOT` override for tests. Library names and card file
  names are validated; a path that resolves outside the library folder is refused.
- `catalog.py` appends `[AVAILABLE CINEMATIC KEYFRAMES]` with codes, descriptions and the
  selection contract. Disabled cards are excluded; images, file names and paths never are.
- `resolver.py` extracts `[KEYFRAME BINDINGS]`, validates the schema, the card existence and
  the enabled state, checks `shot_id` against the existing `[CAMERA JSON]` via
  `camera.split_camera()` (read-only), drops repeated/malformed/unsupported-anchor bindings,
  removes the service block and keeps a library revision + clean-storyboard sha256. It does not
  modify `camera.py`.
- `validator.py` resolves every binding against `DEBUG_DATA`: `frame_start` is the guide
  frame, never a recalculated one. It checks the card file and hash, refuses a repeated take or
  overlapping shot frames, and rejects only proved contradictions in optional card metadata
  (`shot_modes`, `ots_foreground`, `ots_target`, `characters`). Cards without metadata are
  `UNVERIFIED`. `SPATIAL_FACTS_JSON` is optional and adds per-shot character visibility from
  the typed contract; an unreadable contract never blocks the take.
- `h3_adapter.py` calls the stock `MiniMaxH3AddGuide.execute()` once per guide; the H3 frame
  count comes from `FRAME_PER_TOKEN`, so 240 Render frames address 243 H3 frames with the cut
  indices unchanged. Only `minimax_keyframes` is extended: `minimax_refs`, the text embedding,
  the audio metadata and the AV latent keep their identity. An existing guide on the same frame
  is a `CONFLICT` and is kept; a still inside a full-length clip guide is applied with an
  `additive` note, so Structure Control and cinematic keyframes can coexist.
- `server.py` adds `/spatial_director/shot_library/{libraries,manifest,create,add,update,
  delete,image}` and is registered from `comfy_entrypoint()` before ComfyUI calls
  `PromptServer.add_routes()`. It reads `PromptServer` from `sys.modules`, so importing the
  module has no server side effect in tests.
- `web/spatial_director_shot_library.js` adds the gallery to the Shot Library node (library
  select, NEW, ADD IMAGES with multi-select, description editing, ON/OFF, delete) and a
  read-only timeline preview to the Control node. Both are UI only; neither encodes a guide.
- `spatial_director/skills/keyframe_bindings.md` documents the same selection contract for
  users who assemble the storyboard prompt manually.
- Tests: `test_shot_library.py` (23), `test_keyframe_contracts.py` (28),
  `test_keyframe_resolver.py` (21), `test_keyframe_validator.py` (28),
  `test_h3_keyframe_adapter.py` (20), `test_cinematic_keyframes_integration.py` (30). They
  cover atomic persistence, stable codes, path traversal, the REST gallery, the LAB-03
  `K01/K02/K03 -> 0/80/168` routing, service-block removal, unchanged `CAMERA_JSON`, all
  rejection statuses, the real `MiniMaxH3AddGuide` path, `verify_aligned_packing()` with a
  cinematic guide next to the aligned control video, coexistence with the real Structure
  Control node, a library change between runs, and the disabled paths.
- Full suite with a launcher that adds `.` and `tests`: 1153 tests, 6 failures and 1 error,
  all pre-existing (the five external LAB-03 fixture mismatches plus the H3 CLI subprocess
  paths). No new failures.
- Not done on purpose: no image generator, no video extraction, no Qwen, no second director,
  no second camera solver, no change to Render, RCS, the semantic contract, `PackedLayout`,
  Aligned Previs or the ordinary reference numbering. No MiniMax H3 generation was run, so the
  artistic effect of the guides is not claimed.

#### Speech interval parsing fix (after the first review)

- Root cause of `the stated start 00:03.300 is not the contracted 00:00.250`: the gate read the
  **last** `MM:SS.mmm` before the dialogue tag as the start. A sentence that states both ends
  (`… begins a continuous line that ends at 00:03.300:`) or a `from X to Y` interval fed the
  end time into the start comparison.
- `_speech_time_markers()` now classifies every timecode by its introducing phrase (`from`,
  `at`, `begins at` = start; `to`, `until`, `and`, `ends at`, `X–Y` = end) and returns the
  selected start and end with ambiguity flags. Two start-like or two end-like times are
  UNVERIFIED, never silently picked.
- The start and the end are now checked independently. A mismatch within one second is restored
  from the identified Speech Event; a larger mismatch blocks. The repair is idempotent.
- `diagnose_speech()` writes the canonical events, each source window, every timecode with its
  role, the selected markers and the validation report. `nodes.py` saves this plus the verbatim
  prompt to `%TEMP%/spatialdirector_final_gate/<timestamp>_<sha>.txt` immediately before
  `finalize_h3_prompt()`, keeps the last 20 captures and names the file in the raised error.
- Tests: five new cases in `tests/test_final_validation.py` (end time not read as start,
  `from…to` interval, wrong end restored, wrong start/end beyond tolerance blocked, multiple
  start markers stay UNVERIFIED) and one node test for the captured diagnostics file.

#### Camera obligation uniqueness fix

- Root cause of `duplicate CAMERA obligation for shot_02 ['chara']: O094`: `_add()` built the
  uniqueness key from `category, shot_id, entities, facts, records, fact_query` only. One
  resolved camera fact is formatted into two claims — camera placement and eye distance. When
  the camera anchor was also the measured subject, the placement entity list collapsed to
  `['chara']`, identical to the eye-distance list, so the second claim looked like a repeat.
- The key now also carries `measurement`, `temporal_scope` and `coordinate_frame`. These are
  programmatic properties of the claim, not free text. Two genuinely identical claims still
  raise `ContractError`; the check is not disabled or weakened.
- The two obligations keep the same source fact id, the same records and the same entity, and
  remain individually addressable (`camera_placement`, `eye_distance`). No spatial data is
  merged away.
- Tests added to `SyntheticSceneTests`/`CameraMeasurementTests` in
  `tests/test_prompt_contract.py` (5): anchor equal to the subject, anchor distinct from the
  subject, moving camera with placement + eye distance + interval, a true identical claim
  still rejected through `_Builder._add()`, and deterministic serialization/digest with both
  claims. `unmapped` stays empty and `validate_prompt_contract()` stays clean.
- Results: `test_prompt_contract.py` 47/47; bundled semantic/director batch 214/214; full
  suite 1044 tests with the same 5 external LAB-03 fixture failures and 34 `comfy_api` import
  errors as the current baseline.

#### Cinematic Keyframes: node missing from the UI search (diagnosis)

- Reported: `SpatialDirectorCinematicKeyframeControl` is in `/object_info/...` but absent from
  the node search, and the response shows `python_module: custom_nodes.comfyui-workflow-encrypt`.
- The `python_module` value is **not the cause** and is not ours. `comfyui-workflow-encrypt`
  imports `nodes.NODE_CLASS_MAPPINGS` (the live global mapping) and `load_custom_node` stamps
  `RELATIVE_PYTHON_MODULE` on every class in that mapping. Because that pack loads after this
  one, it relabels every node already registered. On this install **2959 of 6570** nodes carry
  `custom_nodes.comfyui-workflow-encrypt`, including all built-in nodes and the long-visible
  `SpatialDirectorRender`. `python_module` only feeds `nodeSource`/`isCoreNode` labels; no
  frontend filter hides a node by it.
- The backend was verified healthy: `/object_info` contains all three nodes with `category:
  SpatialDirector`, `deprecated: false`, `output_node: false`, and well-formed
  `input_order`/`output`/`output_name`. `/object_info` is built per request from
  `NODE_CLASS_MAPPINGS`, with no cache.
- A clean client (frontend 1.58.5) registers all 11 SpatialDirector nodes in
  `LiteGraph.registered_node_types`, exposes all 11 in `nodeDef.visibleNodeDefs`, returns the
  node first from `nodeDef.nodeSearchService.nodeFuseSearch.search('cinematic keyframe')`, and
  lists it in the node library sidebar. The frontend fetches `/object_info` with
  `cache: 'no-store'` and keeps no node-def cache in `localStorage`/IndexedDB, so a page
  loaded after the backend restart always shows the node.
- Therefore a page that still misses the node holds the node list it fetched before this pack
  changed; the reload chord did not reach that window (the desktop shell ignores it). The
  recovery action is the stock command `Comfy.RefreshNodeDefinitions` ("Refresh Node
  Definitions"), which calls `app.refreshComboInNodes()` -> `reloadNodeDefs()`; it was verified
  live by deleting a registered type and restoring it through that call.
- Fix shipped: `web/spatial_director_shot_library.js` now checks, once per session after
  `registerCustomNodes`/`setup`, whether the three node ids are registered. If the registry is
  populated (>=100 types, so a still-booting app is not mistaken for a stale one) and any of
  the three is missing, it runs `app.refreshComboInNodes()` once and logs the recovery. A
  healthy page is untouched: the flag stays unset and no request is made. `node --check`
  passes; a hard reload shows zero SpatialDirector console errors.
- Not changed: no node logic, no output, no schema, no third-party pack. Nothing in our pack
  can repair a page that is already open with old definitions; that page needs one refresh
  from the frontend itself.

### Deterministic speech compilation (uncommitted)

- `speech_events.py` gained `require_structured_speech()` and `silent_speech_block()`.
  `build_speech_block(..., require_structured=False)` keeps the legacy prose importer for
  archived storyboards; the active path fails closed with `STRUCTURED_SPEECH_REQUIRED` /
  `STRUCTURED_SPEECH_INCOMPLETE` and never calls `_speaker_key`/`_timing`. A storyboard that
  declares `[SPEECH EVENTS CONTRACT]` now requires the structured `[SPEECH EVENTS]` block.
- `director_compiler/speech_ir.py` serializes `FactRegistry.speech` plus the RCS identity
  registry into `delivery_spec.speech_ir_version=1`, `speech_complete` and `speech_events`.
  The block lives inside `PromptContract.to_json()`, so one changed word, actor, picture,
  interval or addressee changes `contract_sha256`, `context_id` and the packet id.
  `deserialize_typed_speech()` validates uniqueness, actor/Subject/Picture/addressee
  existence, non-empty text and `0 <= start < end <= duration`.
- `director_compiler/speech_assembly.py` is the deterministic formatter: `format_h3_time()`,
  `speech_slot()` (`{{SD:SPEECH:000001}}`), `build_speech_plan()`, `render_speech_event()`,
  `render_speech_continuation()`, `expand_speech_slots()` and `verify_compiled_speech()`.
  Slots are assigned after a stable sort by start time; the shot is `shot_for_time(start)`;
  crossing cuts use strict `start < cut < end`. The canonical sentence is
  `At MM:SS.mmm, <Subject N> Name (<Picture P>), (Sx), begins speaking[ to ...], ending at
  MM:SS.mmm: <d>[Language] words</d>`. One `<d>` per event, full line once in its start shot,
  two `<scenetrans>` per crossed cut, one continuation sentence per following shot.
- `final_validation.py`: `PromptContext.speech_source` (`STRUCTURED_IR` / `PACKET` /
  `LEGACY_PROSE`); `context_from_contract()` reads the typed IR and uses the obligation-prose
  `_SPEECH_REQUIREMENT` path only for archived contracts. In `STRUCTURED_IR` mode
  `_identify_tags`, `_attributed_speaker`, `_check_speaker_binding`, `_repair_voice_binding`,
  `_repair_speech_time` and `_check_voice_stability` do not run; the gate compares the
  document with the plan and skips the heuristic repairs. `finalize_h3_prompt()` assembles
  before and after the non-speech repairs, so the output is already at its fixed point.
- `_leading_timecode()` no longer reads a canonical block head as a montage timecode
  (recognised by its own generated shape), while an ordinary leading timecode is still
  removed exactly as before.
- `delivery_guard.build_spec()` adds the protected speech block; `director_request` adds the
  derived `context.speech_assembly` plan; `nodes._execute_semantic()` runs the same assembly
  in COMPILER and CORRECTOR and writes `speech_assembly` into DIAGNOSTICS.
- SKILL revisions: `spatial_director/skills/compiler_deterministic_speech.md` and
  `corrector_deterministic_speech.md` carry the identical mandatory section; the CORRECTOR
  revision keeps an already expanded canonical block verbatim.
- Tests: `tests/test_deterministic_speech_assembly.py` (35). Full bundled suite 1334 tests,
  the same 7 failures and 3 errors as the baseline (external LAB-03 fixtures, H3 CLI
  subprocess paths, the RCS audio-task expectation and the pre-existing
  `unknown speech actor` parse). `git diff --check` passes.
- Not done on purpose: no new node, no new model call, no change to geometry, camera,
  visibility, references, RCS text, MASTER SELF-SKILL or the mathematical core. Reused audio,
  voiceover and joint speech remain unsupported until an explicit event type exists.

### Audio 1 production binding (uncommitted)

- `delivery_guard.resolve_transport()` now fills an absent declaration with the production
  assignment: `previs=1`, `audio=[1]`, `source="production_profile"`. A blank `REFERENCE
  TRANSPORT` no longer means "unknown". Audio 1 is wired directly to MiniMax H3 and is never
  visible on a SpatialDirector media input.
- An explicit declaration still wins (`previs=2` and `audio=[]` remain supported profiles).
  Explicit `audio` that is non-empty and not `[1]`, and an authored `SOURCE AUTHORITY` video
  other than `<Video 1>`, raise `CONFIGURATION_CONFLICT`.
- `request_view()` replaces `AUDIO | unassigned | no reference audio number is supplied` with
  `AUDIO | declared | <Audio 1> | voice characteristics reference; dialogue text and timing
  supplied by the structured speech contract`, and upgrades `Task: Ref2VA reference
  generation.` to `+ audio reference`. The source RCS bytes and hash are unchanged.
- `build_spec()` adds `audio_reference` to the delivery contract.
- `repair_delivery()` declares Audio 1 once in `subject_definitions` and `retention_analysis`
  (`reference`, never `fully_copy`), expands the summary task bracket to `[reference generation
  + audio reference]`, removes `No audio reference is assigned for this take.`, and never
  attaches the voice reference to a character. `check_delivery()` reports the same records as
  repairable so the gate fails closed before repair.
- `final_validation`: `_audio_assignment()` reads the protected transport; audio retention is
  verified against it, `<Audio N>` outside the assignment is critical, and `audio reference`
  as a task type is accepted when the contract assigns it (no need to repeat `<Audio 1>` in
  the summary). `_repair_task_type()` uses the assigned task list.
- Replayed the real failing capture
  (`%TEMP%/spatialdirector_final_gate/...CORRECTOR_...txt`): before `FAIL RETENTION_INVALID_ENTRY`,
  after `UNVERIFIED` with no critical findings, speech check PASS, one Audio 1 definition and
  one retention entry, unchanged dialogue, idempotent.
- Skills: full `compiler_skill_v5_7.md` and `corrector_skill_v5_7.md`. The workspace contained
  no v5.6 document, so the base is the published Resolved-Cinematic-Scene-to-H3 SKILL plus the
  deterministic speech revision; only the Audio 1 block is a guaranteed delta.
- Tests: `tests/test_audio_reference_binding.py` (19) plus updated transport expectations in
  `test_h3_delivery_guard.py` and `test_h3_restore.py`. Focused batch 290 tests with only the
  pre-existing `test_resolved_cinematic_scene` audio-task failure.

### Wide Dolly Zoom (uncommitted)

- `SpatialDirectorRender` has two appended inputs requested by the maintainer: `wide_dolly_zoom` (default OFF) and
  `wide_dolly_amount` (0-100 %, default 100). OFF keeps every output and cache key unchanged.
- `spatial_director/wide_dolly.py` runs last in `analyze_scene()`, after Smart Camera Placement and Cinematic
  Motion. It keeps the look-at points, moves the camera back (optionally raised by 15 or 30 degrees) and widens
  `fov_y_deg` until the present HUMAN characters are in frame in every sampled frame.
- Candidates must pass the existing collision, face and occlusion checks. Among those with most characters in
  frame, the one with the least foreground cover wins, e.g. a camera raised over a railing.
- The mode ignores `PERSPECTIVE` and uses tangent scale 1.0 and barrel 0.0: DEBUG_DATA has no optical calibration
  for INTERIOR scenes, so POVShift can reproduce the frame only through a plain lens.
- Changed shots are exported to `CAMERA_JSON` as metric keyframes, like Cinematic Motion shots.
- Tests: `tests/test_wide_dolly.py`.
