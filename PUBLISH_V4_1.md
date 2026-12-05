# SpatialDirector V4.1 + PERSPECTIVE — GitHub publication handoff

> **Historical baseline:** this file describes the V4.1 state. The current working tree also
> contains the Unified Spatial Facts stage and the CUDA/ray modules. Use
> **`PUBLISH_UNIFIED_FACTS.md`** for the current file list, test counts and publication steps.

Status: **ready for maintainer review / not pushed**.

This file is for the next agent or maintainer who publishes the V4.1 serializer and the
`PERSPECTIVE` slider. Do not run git write commands until the maintainer explicitly asks for the
push.

## What this update contains

V4.1 completes the Semantic Compiler Input serializer. It keeps the five V4 blocks and replaces
the remaining parameter lists with ready spatial statements:

- architecture topology: parallel/perpendicular wall groups, boundary-to-boundary gaps, wall
  orientation plus geometric role;
- character staging: walls ahead/behind/left/right, nearest passage, nearest other character,
  furniture footprint edge in the body frame;
- camera/furniture relations: same side, across the furniture, actual camera and subject
  sector labels, line-of-sight crossing as plan geometry only;
- projected furniture axis: near/far ends sorted by camera depth, screen segment clipped to the
  real frame, off-frame axes labelled as off-frame geometry;
- visible surface depth from the existing ID/depth buffers, without storing the full buffers;
- screen interval relations, vertical bounds and visible architectural background;
- visibility split into raster-confirmed, proxy-confirmed, projected-unconfirmed and occluded;
- one aggregated Storyboard-sync statement, and no repeated equipment world order inside shots;
- a `PERSPECTIVE` slider on `SpatialDirectorRender` (0-100, no degrees in the UI, default 31.25).

`PERSPECTIVE` maps linearly to a Smart Camera vertical FOV cap of 30-110 degrees, tangent scale
1.00-1.15 and barrel distortion 0.00-0.03. `0` is rectilinear, `100` is an extreme fisheye, and
the default 31.25 gives a 55-degree FOV cap. The actual profile is stored in
`analysis["projection"]` and `frame["projection"]` and is used by PREVIS, the ID buffers, spatial
analysis and `COMPILER_INPUT`. The slider is part of all three Render cache keys.

The mathematical engine, Blocking Map, camera solving, `CAMERA_JSON`, `DIAGNOSTICS`, `DEBUG_DATA`,
Compiler SKILL and SceneForge are not changed. `PREVIS_FRAMES`, `SPATIAL_TEXT`,
`COMPILER_INPUT` and projection-dependent spatial descriptions intentionally change with the
selected `PERSPECTIVE`.

## Files to publish together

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

- `spatial_director/compact_compiler.py` (old V2/V3 serializer)
- `tests/test_compact_compiler.py`

Do **not** commit generated artifacts:

- `artifacts/lab03_semantic_input_v4.txt`
- `artifacts/lab03_semantic_input_v4_facing.txt`
- `artifacts/lab03_semantic_input_v41_reconstructed.txt`
- `artifacts/` is ignored by git.

## Verification before committing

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

Node integration with ComfyUI's bundled Python:

```powershell
& "D:\ComfyUI-torch2.9-cu130-cp313-v1.2\python_embeded\python.exe" -c "import sys,unittest; R=r'D:/ComfyUI-torch2.9-cu130-cp313-v1.2/ComfyUI'; N=R+'/custom_nodes/ComfyUI-SpatialDirector'; sys.path[:0]=[N,N+'/tests',R]; names=['test_contrast_previs','test_object_occlusion_reporting','test_peripheral_vision','test_proxy_style','test_stage_cache','test_strict_visibility','test_perspective']; s=unittest.TestLoader().loadTestsFromNames(names); r=unittest.TextTestRunner(verbosity=1).run(s); raise SystemExit(0 if r.wasSuccessful() else 1)"
```

Expected: all listed integration tests OK.

Known external fixture mismatch, not a V4.1 regression:

- `test_packet.py`, `test_debug_map.py` and `test_render.py` read
  `J:\SceneForge\runtime\take-packet-lab03.txt` and expect `16 objects / 0 walls`;
  the current file contains `14 objects / 5 walls`.
- Five tests fail on that mismatch. Do not change product code for it.

## Outputs that intentionally change

The V4.1 hashes below were captured before `PERSPECTIVE` existed. `SpatialDirectorRender` now
defaults to 31.25 (55-degree FOV cap), so projection-dependent PREVIS and `COMPILER_INPUT` change
intentionally. Do not use the old hashes as a pass/fail check for this release. They remain valid
only for `analyze_scene()` without a `perspective` argument (legacy full calibration).

The saved LAB-03 reference hashes (pre-perspective):

- `CAMERA_JSON`:
  `010735c4d416b45c2072dc32225a7473eafc65cf431a80d01dfc10da17863dac`
- full `COMPILER_INPUT` (pre-perspective):
  `cdb632d8ab10da4b6d4dc096c186b50eb3ff38c98d7ea84330d29e558e3d7e39`
- `PREVIS_FRAMES` (pre-perspective):
  `c632bea11a4d289822e7d33f21f39a8a03b04943eb72f6db130b29427ae164db`
- `SPATIAL_TEXT` (pre-perspective):
  `e243c4a16ffee4313b749a40a7666d1c2eb0bfe85a180039183bc882a44ebcaf`

`PROMPT` changes intentionally in V4.1, so the old V4 PROMPT text/hash is not a stability
check for this update.

## Suggested commit

Subject:

```text
Add SpatialDirector V4.1 spatial relationships and PERSPECTIVE
```

Body:

```text
Complete the Semantic Compiler Input serializer with ready architecture, body, camera,
furniture, screen and visibility relations, and add a single perspective slider.

- State wall orientation, role and boundary gaps without inferring room membership.
- Describe character surroundings from the resolved body frame and actual geometry.
- Describe camera/furniture sides, line-of-sight crossing and projected furniture axes.
- Clip the projected axis to the real frame and label off-frame geometry.
- Keep visible surface depth compact and do not retain full ID/depth buffers.
- Split raster, proxy, projected and occluded visibility.
- Aggregate repeated Storyboard-sync reasons and remove repeated world equipment order.
- Add PERSPECTIVE: 0-100 maps to FOV cap 30-110, tangent 1.00-1.15 and barrel 0.00-0.03.
- Use the selected projection in PREVIS, ID buffers, spatial analysis and COMPILER_INPUT.
- Add rectilinear/fisheye icons and make PERSPECTIVE part of the Render cache keys.
```

## Publication commands

Repository: `https://github.com/skaf777/ComfyUI-SpatialDirector.git` (`origin`).

Run only after the maintainer approves. The commands below use a feature branch; if the
maintainer asks for a direct `main` push, replace the branch name accordingly.

```powershell
cd D:\ComfyUI-torch2.9-cu130-cp313-v1.2\ComfyUI\custom_nodes\ComfyUI-SpatialDirector

git status --short
git switch -c v4.1-perspective

git add README.md AGENTS.md GITHUB_PENDING.md PUBLISH_V4_1.md `
  spatial_director/compiler.py spatial_director/nodes.py spatial_director/previs_cache.py `
  spatial_director/render_context.py spatial_director/projection.py spatial_director/render.py `
  spatial_director/debug_log.py spatial_director/composition.py spatial_director/orientation.py `
  spatial_director/peripheral_context.py spatial_director/rendered_composition.py `
  spatial_director/scene_projection.py spatial_director/shot_description.py `
  spatial_director/spatial_facts.py spatial_director/spatial_relationships.py `
  tests/test_render_context.py tests/test_stage_cache.py tests/test_perspective.py `
  tests/test_spatial_facts.py tests/test_spatial_relationships.py `
  web/spatial_director_render.js

git status --short
git diff --cached --stat

git commit -m "Add SpatialDirector V4.1 spatial relationships and PERSPECTIVE"
git push -u origin v4.1-perspective
```

Do not use `git add -A` or `git add .`: `artifacts/` and local runtime files must stay out.

If a pull request is requested:

```powershell
gh pr create --base main --head v4.1-perspective `
  --title "Add SpatialDirector V4.1 spatial relationships and PERSPECTIVE" `
  --body-file PUBLISH_V4_1.md
```

Edit the PR body to the summary and verification sections if the full handoff file is not
appropriate for the repository history.

## Post-publish checklist

- [ ] Maintainer reviewed the diff.
- [ ] Only the files listed above are staged.
- [ ] `artifacts/` is not staged.
- [ ] V4.1 unit tests pass.
- [ ] `test_perspective.py` passes.
- [ ] Node integration tests pass.
- [ ] `CAMERA_JSON` and `SPATIAL_TEXT` reference hashes still match.
- [ ] Projection-dependent hash changes are expected from the selected `PERSPECTIVE`.
- [ ] `web/spatial_director_render.js` is included.
- [ ] Commit created.
- [ ] Branch pushed.
- [ ] Pull request opened, if requested.
- [ ] `GITHUB_PENDING.md` removed or marked published after the push.
- [ ] `PUBLISH_V4_1.md` removed after publication if it should not remain in the repository.

## Do not change during publication

- Mathematical engine, Blocking Map geometry, camera solving, visibility or occlusion math.
- `CAMERA_JSON`, `SPATIAL_TEXT`, `DIAGNOSTICS`, `DEBUG_DATA` or full `COMPILER_INPUT` outside
  the `PERSPECTIVE` projection path.
- Compiler SKILL or SceneForge.
- Node outputs, buttons or switches other than the `PERSPECTIVE` input.
- No LLM calls, semantic validators or scene-specific rules.
- No GitHub push without explicit maintainer approval.
