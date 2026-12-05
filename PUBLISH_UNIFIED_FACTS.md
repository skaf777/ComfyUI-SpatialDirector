# SpatialDirector working tree — GitHub publication handoff

Status: **ready for maintainer review / not committed, not pushed**.

Base commit: `7bb8fa0` (`Add Semantic Compiler Input V4 and perspective control`), which is also
`origin/main`. Everything described here is the **uncommitted working tree** on top of that
commit. Do not run git write commands, commit or push until the maintainer explicitly asks for it.

This file supersedes the file lists and test counts in `PUBLISH_V4_1.md` for the current tree.
`git status --short` is the authoritative list. Read `AGENTS.md` before editing any spatial code.

## 1. What the working tree contains

The uncommitted tree combines four stages that were developed in sequence:

1. **V4.1 semantic serializer** — `spatial_facts.py`, `spatial_relationships.py` and the V4
   blocks. Ready.
2. **Unified Spatial Facts** — the stage summarised in section 2. Ready for this handoff, with
   the limitations in section 7.
3. **Ray/GPU acceleration** — untracked `cuda_*`, `ray_*`, `raster_*`, `performance.py`,
   `spatial_query_cache.py`, `structure_control.py`, `requirements-gpu.txt` and their tests.
   These modules are imported by `nodes.py`, `projection.py`, `render.py`, `compiler.py`,
   `previs_cache.py`, `character_motion.py`, `ots_camera.py` and `unified_spatial_facts.py`, so
   the project will **not import** unless they are published with the rest.
4. **OTS optimisation** — `ots_camera.py` changes and `tests/test_ots_optimization.py`.

Do not publish only the files named in section 2. The whole tree must stay importable.

## 2. This stage — Unified Spatial Facts

### Architecture

- `SpatialFactStore` in `unified_spatial_facts.py` now holds the expensive per-pose raster
  samples and a memoized registry of world, architecture, staging, camera, screen and peripheral
  facts. `facts_scope(store)` routes every unified measurement through one store while a
  serializer runs; outside a scope the same functions measure directly, so direct callers and
  tests are unchanged.
- `SpatialFact` gained an optional `uncertainty` field. Sampled visibility, sampled peripheral
  bodies, raster wall bounds, projected axes, screen intervals and depth-tested proxy visibility
  state their evidence limits instead of presenting sampled or proxy values as exact.
- A memoized fact is keyed by the thing that actually determines it: participant geometry,
  camera pose identity, supplied screen bounds, angle settings and time scope. Raster-dependent
  wall bounds also carry the frame/buffer key, so a static camera watching moving characters
  cannot reuse the wrong ID-buffer result.

### Near plane, depth and visibility

- `analyze_frame()` now classifies `behind` and `near_clip` with `bounding_depth()` and stores
  `bounds_near_m` / `bounds_far_m` in the frame record. A position behind the camera requires the
  complete bounding range at nonpositive camera Z; geometry in front of the near plane is
  near-clip, not behind.
- `SCENE PROJECTION JSON`, `RENDERED SHOT COMPOSITION` and `SPATIAL_TEXT` read that one
  classification. `scene_projection.py` no longer recomputes bounding depth.
- `render_context.py` post-processes depth ranges, depth zones and the near-clip status in one
  `attach_depth_state()` used by both `composition_state()` and `descriptions()`.
- Depth notions remain separate: centre camera-Z, bounding-volume range, ID-confirmed visible
  surface range, proxy depth and Euclidean distance. Surface ordering is stated only for disjoint
  ID-confirmed ranges; overlapping ranges stay unordered.

### Removed independent computations

- `rendered_composition.py` and `peripheral_context.py` use the shared `screen_region`,
  `screen_region_axes`, `depth_band`, `frame_edge_sides` and virtual-frustum helpers.
- `shot_description.py` reads character bounds, region and depth from the shared frame state
  instead of re-scanning the ID mask.
- `peripheral_context.py` runs inside `facts_scope` of the same store, so wall bounds, nearby
  walls, peripheral frustum limits and start-of-take geometry are shared with the prompt branch.
- Repeated `WORLD LAYOUT` / `CHARACTER STAGING` measurements (wall descriptors, architecture
  groups, footprint distances, stations, orientation) are memoized once per execution.

### SPATIAL_TEXT

- `SPATIAL_TEXT` is now explicitly allowed to change (the earlier prohibition is resolved).
- It states the near-clip / camera-plane distinction and keeps its existing per-frame report
  format. `PROMPT`, `COMPILER_INPUT` and `SPATIAL_TEXT` present different amounts of detail but
  use the same classification.
- The Render node no longer calls `spatial_text()` itself. It calls
  `prepare_compiler_input(..., spatial=None)`, so `SPATIAL_TEXT` is built inside the compact
  `facts_scope`. The `SPATIAL_TEXT` output and the `[SPATIAL_TEXT]` block of `COMPILER_INPUT` are
  the same string from one formation.
- `test_stage_cache.py` verifies that `spatial_text()` runs with the prepared `SpatialFactStore`
  active, that `COMPILER_INPUT` embeds the same text, and that V4 serialization reuses entries
  already resolved in that store.

### Tests

- `tests/test_unified_spatial_facts.py` gained fact-scope reuse, screen/band helper, virtual
  frustum and record-level near-clip coverage: 19 tests.
- `tests/test_spatial_facts.py` gained a check that `WORLD LAYOUT` and `CHARACTER STAGING` reuse
  the shared architecture facts: 36 tests.
- New `tests/test_unified_invariance.py`:
  - joint scene/camera rotation and translation preserve local spatial relations;
  - arbitrary body directions change anatomy but not the standing position or centre distance;
  - every combination of `OBJECT OCCLUSION`, `FULL SPATIAL CONTEXT` and `PERIPHERAL VISION`
    preserves `CAMERA_JSON` and `PREVIS_FRAMES` byte for byte.

## 3. Files to publish together

### Modified (tracked)

```text
AGENTS.md
GITHUB_PENDING.md
PUBLISH_V4_1.md
README.md
__init__.py
spatial_director/character_motion.py
spatial_director/compiler.py
spatial_director/composition.py
spatial_director/nodes.py
spatial_director/orientation.py
spatial_director/ots_camera.py
spatial_director/parallel.py
spatial_director/peripheral_context.py
spatial_director/previs_cache.py
spatial_director/projection.py
spatial_director/render.py
spatial_director/render_context.py
spatial_director/rendered_composition.py
spatial_director/scene_projection.py
spatial_director/shot_description.py
spatial_director/spatial_facts.py
spatial_director/spatial_relationships.py
tests/test_object_occlusion_reporting.py
tests/test_rendered_composition.py
tests/test_scene_projection.py
tests/test_shot_description.py
tests/test_spatial_facts.py
tests/test_stage_cache.py
```

### New (untracked)

```text
requirements-gpu.txt
spatial_director/cuda_kernels.py
spatial_director/cuda_rasterizer.py
spatial_director/performance.py
spatial_director/raster_backend.py
spatial_director/raster_prepare.py
spatial_director/ray_cpu.py
spatial_director/ray_cuda.py
spatial_director/ray_engine.py
spatial_director/ray_geometry.py
spatial_director/ray_kernels.py
spatial_director/spatial_query_cache.py
spatial_director/structure_control.py
spatial_director/unified_spatial_facts.py
tests/benchmark_render.py
tests/benchmark_smart_camera.py
tests/test_cuda_backend.py
tests/test_cuda_rasterizer.py
tests/test_cuda_render_parity.py
tests/test_ots_optimization.py
tests/test_ray_engine.py
tests/test_ray_parity.py
tests/test_spatial_query_cache.py
tests/test_structure_control.py
tests/test_unified_invariance.py
tests/test_unified_spatial_facts.py
PUBLISH_UNIFIED_FACTS.md
```

Do not commit generated artifacts. `artifacts/` is ignored, and the old
`artifacts/lab03_semantic_input_*` files are not part of the source tree.

## 4. Verification before committing

Use ComfyUI's bundled Python. The system Python does not provide `comfy_api`, so node tests fail
to import there even when the product code is fine.

### Full suite (authoritative)

```powershell
& "D:\ComfyUI-torch2.9-cu130-cp313-v1.2\python_embeded\python.exe" -c "import sys,unittest; R=r'D:/ComfyUI-torch2.9-cu130-cp313-v1.2/ComfyUI'; N=R+'/custom_nodes/ComfyUI-SpatialDirector'; sys.path[:0]=[N,N+'/tests',R]; s=unittest.TestLoader().discover(N+'/tests', pattern='test_*.py', top_level_dir=N+'/tests'); r=unittest.TextTestRunner(verbosity=1).run(s); raise SystemExit(0 if r.wasSuccessful() else 1)"
```

Expected on the current tree: **460 tests, 5 failures, 0 errors**. The five failures are the
known external LAB-03 fixture mismatch and are identical to the pre-change baseline
(452 tests, the same five test names):

```text
test_debug_map.Lab03DebugMap.test_shot_statuses_and_authored_cameras
test_packet.Lab03Packet.test_brief_holds_the_geometry
test_packet.Lab03Packet.test_diagnostics_report_the_packet
test_packet.Lab03Packet.test_scene_json_is_the_resolved_scene
test_render.Lab03Integration.test_prompt_is_unchanged_and_the_camera_block_is_gone
```

Reasons: `J:\SceneForge\runtime\take-packet-lab03.txt` currently resolves to
`14 objects / 5 walls` instead of the expected `16 objects / 0 walls`, and the Debug Map packet
returns `no_placement` where the fixture expects `not_checked`. Do not change product code for
this mismatch.

### Targeted checks

```powershell
python -m unittest discover -s tests -p "test_spatial_facts.py"            # 36 OK
python -m unittest discover -s tests -p "test_unified_spatial_facts.py"    # 19 OK
python -m unittest discover -s tests -p "test_spatial_relationships.py"    # 13 OK
python -m unittest discover -s tests -p "test_orientation.py"              # 20 OK
python -m unittest discover -s tests -p "test_render_context.py"           #  7 OK
python -m unittest discover -s tests -p "test_compiler.py"                 #  6 OK
python -m unittest discover -s tests -p "test_perspective.py"              #  4 OK
```

Node integration and toggle combinations must use the embedded Python launcher from section 4;
the relevant modules are `test_peripheral_vision` (12), `test_character_peripheral` (10),
`test_stage_cache` (7), `test_result_cache` (5) and `test_unified_invariance` (3), 37 tests
together, all OK in the handoff run. The combined serializer/peripheral/staging batch used for
the earlier handoff was 87 tests: `test_unified_spatial_facts` (19) + `test_spatial_facts` (36)
+ `test_peripheral_vision` (12) + `test_character_peripheral` (10) + `test_stage_cache` (7)
+ `test_unified_invariance` (3).

## 5. Output stability

- `CAMERA_JSON` and `PREVIS_FRAMES` are preserved by design and covered by
  `test_unified_invariance.py` across all toggle combinations. Smart Camera, Blocking Map,
  camera trajectories and previs rendering were not changed in this stage.
- `PROMPT`, `SPATIAL_TEXT` and `COMPILER_INPUT` may change: the tree contains V4.1 and the
  Unified Spatial Facts serializer.
- Do **not** use the old LAB-03 hashes in `GITHUB_PENDING.md` / `PUBLISH_V4_1.md` as pass/fail
  checks. They were captured before `PERSPECTIVE`, and the Render node default is now 31.25.
  They remain valid only for `analyze_scene()` called without a `perspective` argument.
- LAB-03 hashes were not re-verified in this stage. The external packet file itself differs from
  the one those hashes were captured from, so a mismatch would not be conclusive.

## 6. Publication commands

Run only after the maintainer approves. Use an explicit file list; do not use `git add -A` or
`git add .`.

```powershell
cd D:\ComfyUI-torch2.9-cu130-cp313-v1.2\ComfyUI\custom_nodes\ComfyUI-SpatialDirector

git status --short
git switch -c unified-spatial-facts

git add AGENTS.md README.md __init__.py GITHUB_PENDING.md PUBLISH_V4_1.md PUBLISH_UNIFIED_FACTS.md

git add spatial_director/character_motion.py spatial_director/compiler.py `
  spatial_director/composition.py spatial_director/nodes.py spatial_director/orientation.py `
  spatial_director/ots_camera.py spatial_director/parallel.py spatial_director/peripheral_context.py `
  spatial_director/previs_cache.py spatial_director/projection.py spatial_director/render.py `
  spatial_director/render_context.py spatial_director/rendered_composition.py `
  spatial_director/scene_projection.py spatial_director/shot_description.py `
  spatial_director/spatial_facts.py spatial_director/spatial_relationships.py `
  spatial_director/unified_spatial_facts.py spatial_director/performance.py `
  spatial_director/raster_backend.py spatial_director/raster_prepare.py `
  spatial_director/cuda_kernels.py spatial_director/cuda_rasterizer.py `
  spatial_director/ray_cpu.py spatial_director/ray_cuda.py spatial_director/ray_engine.py `
  spatial_director/ray_geometry.py spatial_director/ray_kernels.py `
  spatial_director/spatial_query_cache.py spatial_director/structure_control.py

git add tests/test_object_occlusion_reporting.py tests/test_rendered_composition.py `
  tests/test_scene_projection.py tests/test_shot_description.py tests/test_spatial_facts.py `
  tests/test_stage_cache.py `
  tests/test_unified_spatial_facts.py tests/test_unified_invariance.py `
  tests/test_ots_optimization.py tests/test_spatial_query_cache.py tests/test_structure_control.py `
  tests/test_cuda_backend.py tests/test_cuda_rasterizer.py tests/test_cuda_render_parity.py `
  tests/test_ray_engine.py tests/test_ray_parity.py `
  tests/benchmark_render.py tests/benchmark_smart_camera.py requirements-gpu.txt

git status --short
git diff --cached --stat

git commit -m "Add Unified Spatial Facts, V4.1 relations and GPU ray acceleration"
git push -u origin unified-spatial-facts
```

If the maintainer prefers one direct `main` push, replace the branch name. If the PR is requested:

```powershell
gh pr create --base main --head unified-spatial-facts `
  --title "Add Unified Spatial Facts, V4.1 relations and GPU ray acceleration" `
  --body-file PUBLISH_UNIFIED_FACTS.md
```

Inspect `git diff --cached --stat` before committing. If a file is missing from the explicit
list, add it deliberately; never fall back to `git add -A`.

### Suggested commit body

```text
Complete the semantic serializer on one spatial fact source and publish the GPU backend.

Unified Spatial Facts
- Add SpatialFactStore memoization and facts_scope shared by PROMPT, SPATIAL_TEXT and
  peripheral context.
- Classify behind-camera and near-clip once from bounding_depth; all text branches read it.
- Add screen, band, frame-edge and virtual-frustum helpers and remove local copies.
- Read character bounds from the shared frame state instead of re-scanning the ID mask.
- Add fact uncertainty for sampled, proxy, raster-bound and projected measurements.
- Keep centre depth, bounding range, visible-surface range and proxy depth separate.

V4.1 serializer
- Architecture, staging, camera, furniture, screen and visibility statements from resolved
  geometry, including finite wall footprints and disjoint depth ordering.

GPU / ray backend
- Add CUDA rasterizer, CPU/CUDA ray sessions, spatial query cache, structure control and
  performance accounting, with parity and benchmark tests.
```

## 7. Known limitations and open items

1. The adaptive projected worktop axis checks chord deviation at quarter/mid/three-quarter
   points of each accepted segment. It is not a proven global error bound; the text labels the
   result as a sampled projected axis, not a visible edge.
2. Some raster facts keep the honest scope `sampled pose; frame membership stored separately`.
   `SpatialFactStore.frames` binds every requested frame index to its pose, so membership is
   unambiguous, but the fact itself is not stamped with one frame index.
3. The five external LAB-03 failures above are fixture mismatches, not code regressions.
4. Old LAB-03 `PREVIS_FRAMES` / `COMPILER_INPUT` / `SPATIAL_TEXT` hashes are stale relative to the
   `PERSPECTIVE` default and were not re-verified.
5. Do not extend the `PERSPECTIVE` projection exception to any other output.

## 8. Post-publish checklist

- [ ] Maintainer reviewed the full working tree, including the untracked GPU/ray modules.
- [ ] Only explicitly listed files are staged; `artifacts/` and runtime files are excluded.
- [ ] Full suite run on the final files: 460 tests, only the five known fixture failures.
- [ ] Targeted serializer and node tests pass.
- [ ] `CAMERA_JSON` and `PREVIS_FRAMES` invariance test passes.
- [ ] Commit created.
- [ ] Branch pushed.
- [ ] PR opened, if requested.
- [ ] `GITHUB_PENDING.md` marked published or removed.
- [ ] This file removed after publication if it should not remain in the repository.
