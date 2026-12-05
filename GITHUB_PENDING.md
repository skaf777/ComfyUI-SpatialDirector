# Pending GitHub publication

Status: **PENDING — not published**

> **Current tree (2026-12-05):** the working tree now contains the V4.1 serializer, the Unified
> Spatial Facts stage, and the CUDA/ray acceleration modules. The authoritative handoff is
> **`PUBLISH_UNIFIED_FACTS.md`**. The file lists and test counts below describe the earlier V4.1
> baseline and are incomplete; `git status --short` is authoritative.

This marker records the SpatialDirector V4/V4.1 work and the `PERSPECTIVE` slider so it is not
lost between agent sessions. Do not push or open a pull request until the maintainer explicitly
asks for it.

Historical V4.1 handoff: **`PUBLISH_V4_1.md`**.
Current handoff: **`PUBLISH_UNIFIED_FACTS.md`**.

## What must be published together

Modified:

- `README.md`
- `spatial_director/compiler.py`
- `spatial_director/nodes.py`
- `spatial_director/previs_cache.py`
- `spatial_director/render_context.py`
- `spatial_director/projection.py`
- `spatial_director/render.py`
- `spatial_director/debug_log.py`
- `spatial_director/composition.py`
- `spatial_director/orientation.py`
- `spatial_director/peripheral_context.py`
- `spatial_director/rendered_composition.py`
- `spatial_director/scene_projection.py`
- `spatial_director/shot_description.py`
- `tests/test_render_context.py`
- `tests/test_stage_cache.py`

New:

- `spatial_director/spatial_facts.py`
- `spatial_director/spatial_relationships.py`
- `tests/test_spatial_facts.py`
- `tests/test_spatial_relationships.py`
- `tests/test_perspective.py`
- `web/spatial_director_render.js`
- `AGENTS.md`
- `GITHUB_PENDING.md`
- `PUBLISH_V4_1.md`

Replaced/removed from the local working tree:

- `spatial_director/compact_compiler.py` (old V2/V3 compact serializer)
- `tests/test_compact_compiler.py`

Do not publish generated artifacts:

- `artifacts/lab03_semantic_input_v4.txt`
- `artifacts/lab03_semantic_input_v4_facing.txt`
- `artifacts/lab03_semantic_input_v41_reconstructed.txt`
- `artifacts/` is ignored by git.

## Summary for the commit / PR

- Replace the `PROMPT` serializer with Semantic Compiler Input V4.1 inside the existing five
  blocks: `REFERENCE BINDINGS`, `WORLD LAYOUT`, `CHARACTER STAGING`, `SHOT COMPOSITIONS`,
  `APPEARANCE AND PERFORMANCE`.
- Add the `PERSPECTIVE` slider to `SpatialDirectorRender`: 0-100, no degrees, default 31.25 for a
  55-degree Smart Camera FOV cap. `0` is rectilinear and `100` is an extreme fisheye.
- Map the slider linearly to FOV cap 30-110, tangent scale 1.00-1.15 and barrel distortion
  0.00-0.03. Pass the actual profile to PREVIS, ID buffers, spatial analysis and
  `COMPILER_INPUT`.
- The `PERSPECTIVE` input intentionally changes projection-dependent PREVIS, `SPATIAL_TEXT` and
  `COMPILER_INPUT`; other outputs stay unchanged.
- Keep `CAMERA_JSON`, `DIAGNOSTICS` and `DEBUG_DATA` unchanged. `SPATIAL_TEXT` may change only
  through projection-dependent descriptions.
- State architecture, body, camera, furniture, screen and visibility relations directly from the
  resolved geometry; do not make the compiler reconstruct them from coordinates.
- Use boundary-to-boundary distance for wall gaps and keep the matched wall and distance as one
  value.
- Store wall orientation, role and room assignment separately; do not infer room membership.
- Sort projected furniture-axis ends by depth before stating screen direction, clip the visible
  segment to the real frame and label fully off-frame axes as off-frame geometry.
- Classify camera and subject positions separately; do not replace different furniture sectors
  with one generic corner statement.
- Keep visible surface depth compact from the existing buffers; do not retain full ID/depth
  buffers.
- Split raster-confirmed, proxy-confirmed, projected-unconfirmed and occluded visibility.
- Aggregate repeated Storyboard-sync reasons and remove repeated world equipment order from
  shots.
- Document the `coordinate_frame_unverified` audit in `AGENTS.md`; the sync gate itself is not
  changed.

## Verification before publishing

From `custom_nodes/ComfyUI-SpatialDirector`:

```powershell
python -m unittest discover -s tests -p "test_spatial_facts.py"
python -m unittest discover -s tests -p "test_spatial_relationships.py"
python -m unittest discover -s tests -p "test_render_context.py"
python -m unittest discover -s tests -p "test_compiler.py"
python -m unittest discover -s tests -p "test_perspective.py"
```

Expected:

- `test_spatial_facts.py`: 33/33 OK
- `test_spatial_relationships.py`: 13/13 OK
- `test_render_context.py`: 7/7 OK
- `test_compiler.py`: 6/6 OK
- `test_perspective.py`: 4/4 OK

Node integration with ComfyUI's bundled Python: all listed integration tests pass. The command
is in `PUBLISH_V4_1.md`.

Known external fixture issue: five tests in `test_packet.py`, `test_debug_map.py` and
`test_render.py` read `J:\SceneForge\runtime\take-packet-lab03.txt` and expect
`16 objects / 0 walls`; the current file has `14 objects / 5 walls`. Do not change the product
code for that mismatch.

## Hash checks on the saved LAB-03 input

The V4.1 hashes below were captured before `PERSPECTIVE` existed. The Render node now defaults to
31.25 (55-degree FOV cap) instead of the legacy full calibration, so projection-dependent
`PREVIS_FRAMES` and `COMPILER_INPUT` change intentionally. Do not use the old hashes as a
pass/fail check for this release. They remain useful only when calling `analyze_scene()` without a
`perspective` argument (legacy full calibration).

- `CAMERA_JSON`:
  `010735c4d416b45c2072dc32225a7473eafc65cf431a80d01dfc10da17863dac`
- full `COMPILER_INPUT` (pre-perspective):
  `cdb632d8ab10da4b6d4dc096c186b50eb3ff38c98d7ea84330d29e558e3d7e39`
- `PREVIS_FRAMES` (pre-perspective):
  `c632bea11a4d289822e7d33f21f39a8a03b04943eb72f6db130b29427ae164db`
- `SPATIAL_TEXT` (pre-perspective):
  `e243c4a16ffee4313b749a40a7666d1c2eb0bfe85a180039183bc882a44ebcaf`

`PROMPT` changes intentionally in V4.1, so the old V4 PROMPT hash is not a stability check for
this update.

## Publication checklist

- [ ] Maintainer reviewed the working tree.
- [ ] `AGENTS.md` included.
- [ ] `GITHUB_PENDING.md` included.
- [ ] `PUBLISH_V4_1.md` included.
- [ ] V4.1 tests pass.
- [ ] `test_perspective.py` passes.
- [ ] Node integration tests pass.
- [ ] Only the listed files staged; `artifacts/` excluded.
- [ ] `web/spatial_director_render.js` staged.
- [ ] Commit created.
- [ ] Branch pushed.
- [ ] Pull request opened, if requested.
- [ ] `GITHUB_PENDING.md` removed or marked published after the push.
- [ ] `PUBLISH_V4_1.md` removed after publication if it should not remain.

## Explicitly not part of this publication

- No changes to the mathematical engine, Blocking Map, camera solving, visibility or occlusion.
- No changes outside the projection path to PREVIS, `CAMERA_JSON`, `SPATIAL_TEXT`, `DIAGNOSTICS`,
  `DEBUG_DATA` or full `COMPILER_INPUT`.
- `PERSPECTIVE` is the only new input and the only intentional projection-dependent output change.
- No semantic prompt validators or extra LLM calls.
- No GitHub push performed by the agent.
