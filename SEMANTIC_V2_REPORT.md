# SpatialDirector Semantic Compiler V2.0 — implementation report

Date: 2026-12-06. Checkpoint of the pre-V2 tree:
`artifacts/checkpoints/2026-12-06_pre_semantic_v2/` (378 files, ignored by git).

## 1. Architecture

```text
SpatialDirector Render analysis
  -> typed Semantic Fact Registry          (semantic_v2/facts.py, extract.py)
  -> versioned JSON contract               (semantic_v2/contract.py)
  -> Semantic Content Planner              (semantic_v2/planner.py)
  -> Semantic Validator                    (semantic_v2/validator.py)
  -> Controlled Language Realizer          (semantic_v2/realize.py)
  -> Compilation Manifest                  (semantic_v2/manifest.py)
  -> restricted artistic additions         (semantic_v2/editor.py)
  -> protected six-field H3 assembly       (semantic_v2/assembly.py)
  -> MiniMax H3 prompt
```

The extractor reads `analysis`, the compact per-pose states already produced for V4 and the
shared `unified_spatial_facts` measurements. It never parses V4 prose. The legacy V4 text
compiler remains available and unchanged.

## 2. Files

New package `spatial_director/semantic_v2/`:

- `__init__.py`, `ontology.py`, `facts.py`, `contract.py`
- `extract.py`, `planner.py`, `validator.py`, `realize.py`
- `manifest.py`, `editor.py`, `author.py`, `assembly.py`
- `pipeline.py`, `cli.py`

Modified:

- `spatial_director/nodes.py` — trailing `SPATIAL_FACTS_JSON` output; existing outputs keep
  their order and content.
- `spatial_director/h3_node.py` — the existing `PROMPT` input auto-detects the contract schema;
  V4 text keeps the legacy path.
- `spatial_director/__init__.py` — version 1.16.0.
- `README.md`, `AGENTS.md`.

Tests and artifacts:

- `tests/test_semantic_v2.py` — 40 tests.
- `tests/test_semantic_v2_integration.py` — 5 tests.
- `artifacts/semantic_v2_compare.py`, `artifacts/semantic_v2_comparison.md`.
- `artifacts/checkpoints/2026-12-06_pre_semantic_v2/`.

## 3. Structured contracts

`spatialdirector.semantic_facts/2.0`:

```json
{
  "schema": "spatialdirector.semantic_facts/2.0",
  "sha256": "<canonical registry hash>",
  "registry": {
    "entities": [...],
    "shots": [...],
    "facts": [...],
    "speech": [...],
    "author_text": "...",
    "diagnostics": [...],
    "speech_complete": true,
    "speech_unresolved": []
  }
}
```

Each fact carries `fact_id`, `predicate`, `subject_id`, `object_id`, `coordinate_frame`,
`temporal_scope`, `source`, `certainty`, `unit`, `shot_id`, optional `start_s`/`end_s`,
`measurement`, `uncertainty`, `evidence` and a typed `value` object. Values are dataclasses with
numeric fields (`distance_m`, `x_min`/`x_max`, `centre_m`, `near_m`/`far_m`, ...), not one
untyped string. Coordinate frames: `world`, `entity_local`, `anatomical`, `camera`, `screen`,
`none`. Temporal scopes: `whole_take`, `shot`, `frame`, `time_interval`,
`instantaneous_event`.

## 4. Supported relation matrix

| Family | Predicates | Source / realization |
| --- | --- | --- |
| Identity | `identity` | Scene registry; subject/world fragments |
| Reference | `reference_binding` | Picture/proxy binding; subject/world fragments |
| Position | `physical_position` | Resolved bounding volume; world/staging |
| Orientation | `body_orientation` | Body forward and footprint axes; staging and shots |
| RelativePosition | `relative_position` | Station, wall relation, nearest character, nearest other object, near wall |
| Distance | `distance` | Base-to-edge, centre-to-centre, footprint/wall gaps |
| Alignment | `alignment` | Wall parallel/perpendicular and object long axis |
| Attachment | `attachment` | Type and validator present; only explicit evidence would be emitted |
| Contact | `contact` | Plan footprint touch/overlap; explicitly not a surface-contact claim |
| Containment | `containment` | Bounding-volume containment |
| Support | `support` | Bounds above a parent footprint/top |
| ScreenBounds | `projected_bounds`, `screen_bounds` | Full mathematical projection (may exceed the frame) and confirmed/approximate visible bounds inside [0, 1] |
| ScreenOrder | `screen_order`, `screen_overlap` | Disjoint intervals, partial/nested overlap, indeterminate |
| ScreenAxis | `screen_axis` | Projected top axis; orientation and depth direction separate |
| ScreenArea | `screen_area` | Raster visible area or approximate proxy area |
| Depth | `depth` | Camera-space centre depth, visible surface range, band |
| Visibility | `visibility` | V/P/E/H/B/O/U/N categories |
| Occlusion | `occlusion` | Occluder ids and visible fraction; never inferred from screen overlap |
| Crop | `crop` | Visible-mask frame edges / projected bounds |
| CameraRelation | `camera_relation`, `camera_view` | Camera pose, anchor, axis relation, subject view |
| TemporalEvent | `visibility_change`, `camera_move`, `character_move`, `scale_change` | Exact times, intervals and cause |

Initial-frame camera, cast, screen, depth, occlusion and crop facts use the `frame` temporal
scope with the sampled frame time, not the whole shot. A dedicated scope sentence introduces the
initial-frame composition, and later state changes are separate timed events.

### Projected versus visible screen bounds

`projected_bounds` is the complete mathematical projection. Its source coordinates are retained
verbatim and may lie outside `[0, 1]`. The frame intersection is derived separately as
`clipped_x_min/x_max/y_min/y_max` and the `intersects_frame`, `fully_inside`, `fully_outside`
and `clipped_edges` flags. Clipping never writes back into the source coordinates, and an
intersection is not evidence of visible pixels.

`screen_bounds` is restricted to `visible` and `approximate-visible` bounds and must lie inside
`[0, 1]`. Its `region_horizontal`/`region_vertical` fields are computed from those visible
bounds, never from the full projection. A legacy contract that stored a full projection in
`screen_bounds` with a projected bounds type, or with coordinates outside `[0, 1]` and no visible
area, is upgraded on load to `projected_bounds` with the same source coordinates; the validator
remains active for the upgraded fact.

## 5. Old/new comparison on identical resolved geometry

`artifacts/semantic_v2_comparison.md`:

- Legacy V4 candidate: 334 words.
- Semantic Compiler V2.0: 916 words.
- V2.0 facts: 59; required 51; expressed 51; missing 0.
- Legacy prompt SHA-256: `c4e4f4e0faeed1c5f989c456f92a759f0686384d66294bdefbf39629bd701927`
- V2.0 prompt SHA-256: `796a05c9cdcae4a2be56840cbda745649c394605f0311dbe2a824d22d78493e7`

The legacy comparison still contains the historical `from the None` camera anchor defect and
loses the physical station/edge offsets; the V2.0 output retains the station fraction, nearest
end, edge distance, screen bounds, visible area, depth, occlusion and the camera anchor.
The comparison is a text/fact comparison, not a video-quality measurement.

## 6. Mandatory-fact preservation

`compile_registry()` builds a manifest with one entry per fragment:

```json
{
  "fragment_id": "frag_0004",
  "fact_ids": ["f_0012", "f_0013"],
  "template_id": "station_v1",
  "protected": true,
  "parameters": {"label": "Niza", "fraction": 0.13, "...": "..."},
  "checksum": "<sha256>"
}
```

The manifest is internal and is never sent to H3. A missing required fact is a compilation
error, not a shortened prompt. `verify_manifest()` re-renders every fragment from its typed
parameters and rejects checksum or content changes. `audit_claims()` independently rejects
unsupported words such as `fills`, `centered`, `in front of`, `touching`, `resting on`,
`completely visible`, unsupported `behind`/`across`/`along` claims.

## 7. Test results

- `tests/test_semantic_v2.py`: 40 tests, OK. Covers the item 17 matrix, typed JSON round trip,
  extraction invariants, initial-frame scoping,
  planner/validator contradictions, editor restrictions, property-generated values, renaming,
  entity ordering, world translation, mirrored screen composition, added/irrelevant entities,
  and extraction invariants (screen order only from disjoint intervals).
- `tests/test_semantic_v2_integration.py`: 5 tests, OK. Render -> `SPATIAL_FACTS_JSON` ->
  six-field prompt; deterministic contract; ASCII-map independence; explicit protocol errors;
  restricted editor additions preserve the prompt and report invalid text.
- Focused existing + new suite: 174 tests, OK.
- Full suite with the embedded interpreter: 672 tests, 6 failures, 1 error. Five are the known
  external LAB-03 fixture failures (`14 objects / 5 walls` and `no_placement`). Two subprocess
  CLI tests fail only because the embedded interpreter does not put the custom-node folder on
  `sys.path`; they pass with the system interpreter. No new semantic or regression-test failure.
- The legacy path is still covered by the existing D04 hash test and the six-field tests.

## 8. Remaining limitations

- Attachment has no automatic extractor rule; it stays absent unless explicit evidence is added.
  Contact is plan-footprint contact, not proof of surface contact.
- The projected top axis uses sampled projection with a sampled deviation bound, not a proven
  global error bound.
- OPEN/CUSTOM visibility and area are depth-tested proxy results and are labelled approximate.
- Performance actions and speech are validated against authored quotes by the existing
  performance contract; the compiler does not infer new actions from geometry.
- The V2.0 prompt is longer than the legacy candidate because mandatory facts are not dropped.
  There is no automatic compression step that can remove required facts.
- The editor is a structured contract, not an LLM. Extra additions are supplied through
  `PERFORMANCE_JSON.artistic_additions`; invalid additions are diagnosed and skipped while the
  spatial prompt is preserved.
- Successful compilation does not prove that MiniMax H3 will follow the prompt; video
  adherence was not measured here.
- The new Render output is an additive interface change. Existing outputs keep their order and
  content, and the legacy workflow can ignore the new slot. If a scene cannot be expressed as a
  complete contract, Render keeps its legacy outputs, warns, and emits a contract with an
  explicit `error` member instead of a silently partial registry; the H3 compiler rejects it.
- The live contract file containing `f_0456`, `f_0583` and `f_0720` was not present in the
  workspace. The exact `f_0720` payload is reproduced verbatim in the regression tests, and the
  generic invariants cover the whole class: no `screen_bounds` fact may carry projected
  coordinates, and every projected fact keeps its source coordinates while exposing a separate
  clipped intersection.

## 9. Switching the workflow

Legacy (unchanged):

```text
SpatialDirector Render PROMPT -> SpatialDirector H3 Compiler PROMPT
```

Semantic Compiler V2.0:

```text
SpatialDirector Render SPATIAL_FACTS_JSON -> SpatialDirector H3 Compiler PROMPT
SpatialDirector Render ...                 SpatialDirector H3 Compiler PERFORMANCE_JSON (optional)
```

The node detects `spatialdirector.semantic_facts/2.0` and runs V2.0; V4 text runs the legacy
path. If `PERFORMANCE_JSON` is empty, appearance and environment are read from the author
block and speech from the structured `[SPEECH EVENTS]` block.

CLI:

```bash
python -m spatial_director.semantic_v2.cli \
  --contract D04.spatial_facts.json \
  --performance D04_performance.json \
  --out D04
```

Outputs `D04.h3.txt` and `D04.manifest.json` (the manifest is internal).

## 10. Content selection and aggregation (2026-12-07)

The mandatory-fact policy from V2.0 produced a correct but unusable prompt: 11 299 words on
the real LAB-03 contract. The compiler now separates fact storage from fact expression.

### Roles

`planner.plan_facts()` assigns `critical`, `compositional`, `supporting`, `redundant` or
`technical` to every fact, with a reason. Mandatory is defined by the effect on
reproduction. `FactPlan.required` holds critical facts, `contextual` holds compositional
facts; both must be expressed. Supporting, redundant and technical facts stay in the
registry and appear in the manifest with a status and a reason.

A missing critical or compositional fact is still a compilation error. The plan reports
both missing sets separately.

### Aggregation

`realize.py` produces group sentences instead of one sentence per fact:

- room extents and wall groups, with pictures bound to the wall side;
- equipment on its wall and on the primary support, ordered along the support's long axis;
- station groups with end distance, edge distance, mutual or parallel facing;
- symmetric nearest-neighbour pairs stated once;
- camera anchor, side, end, height, direction, field of view and axis relation;
- per-shot cast with station, view side, body screen direction, spans, depth, occlusion and
  crop;
- primary support, three principal objects, named slivers, projected axis, background walls;
- one screen-order chain per shot, split at overlapping intervals;
- timed camera, scale and visibility changes;
- authored shot directions with speech removed when the contract carries it.

### Manifest

`Manifest.fact_status` records `(fact_id, status, reason, fragment_id)` for every fact.
`Fragment.direct_fact_ids` separates direct statements from aggregated facts, while
`Fragment.fact_ids` keeps the complete trace of every claim in the sentence. The manifest
stays internal.

### Validation

`validator.validate()` now structurally validates the complete registry, not only the
selected plan. Technical facts such as a malformed projection are still checked.

### Result on the real contract

| | Before | After |
| --- | ---: | ---: |
| Words | 11 299 | 3 639 |
| Repeated sentence instances | 116 | 7 |
| `detailed_description` words | 8 400 | 2 623 |
| Projections / clipped intersections | 3 / 3 | 0 / 0 |
| Footprint gaps | 38 | 0 |
| Absolute X/Z statements | 72 | 0 |
| Pairwise left/right statements | 25 | 0 |

Fact coverage: 171/171 critical and 170/170 compositional expressed; 14 direct, 358
aggregated, 2 redundant, 247 technical, 265 excluded with a reason and retained in JSON.

Tests: `tests/test_semantic_aggregation.py` (11), updated `tests/test_semantic_v2.py`
(41) and `tests/test_semantic_v2_real_fixture.py` (8). The node test in the embedded
interpreter returns the compiled prompt unchanged.

Artifacts: `artifacts/lab03_h3_prompt_compact.txt`,
`artifacts/lab03_h3_manifest_compact.json`, `artifacts/semantic_v2_compaction.py`,
`artifacts/semantic_v2_compaction_report.md`.

Remaining limitation: the reference prompts `LAB03_Irma_H3_corrected.txt` and
`LAB03_Irma_three_shots_recompiled.txt` are not present in the workspace, so the D04
candidate was used as the structural reference. The output is above the 2 000–2 500 word
guideline because the take has five shots; per-shot density is lower than D04.
