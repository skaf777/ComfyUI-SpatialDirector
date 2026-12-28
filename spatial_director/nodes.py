"""The SpatialDirector nodes.

Packet reads a TAKE_PACKET copied from SceneForge. Render reads the storyboarder's camera block, projects the
metric scene at 24 fps, writes the composition and renders the same geometry as a 640x360 graybox previs
IMAGE batch, and hands the actually computed staging and cameras to Debug Map. No video file is written.
"""

import json
import hashlib
import logging
import warnings

from comfy_api.latest import ComfyExtension, io, ui

from .camera import read_camera
from .compiler import prepare_compiler_input, finish_compiler_input, compact_peripheral_data
from .spatial_facts import serialize as semantic_compiler_input
from .spatial_facts import serialize_with_blocks, spatial_context_blocks
from .composition import diagnostics
from .debug_log import begin_render
from .debug_map import debug_json, read_debug_data
from .packet import (artistic_prompt, diagnostics as packet_diagnostics, packet_duration, parse_packet,
                     resolved_scene_json, spatial_brief, storyboard_input)
from .h3_node import SpatialDirectorH3Compiler
from .previs_cache import ResultCache
from . import disk_cache
from .peripheral_context import DEFAULT_PERIPHERAL_HORIZONTAL, DEFAULT_PERIPHERAL_VERTICAL
from .projection import PERSPECTIVE_DEFAULT, analyze_scene, read_scene
from .render import h3_aligned_previs_count, render_frames
from .render_context import RenderContext
from .spatial_binding import apply_wall_bindings, validate_native_inputs
from .spatial_masks import SpatialMaskPacket
from .jit_world_data import JitWorldPacket

CATEGORY = "SpatialDirector"
SPATIAL_MASKS_TYPE = io.Custom("SPATIALDIRECTOR_SPATIAL_MASKS")
JIT_WORLD_TYPE = io.Custom("SPATIALDIRECTOR_JIT_WORLD_DATA")
PREVIS_RESULT = ResultCache()
PREVIS_BASE = ResultCache()
PREVIS_DESCRIPTION = ResultCache()


class SpatialDirectorPacket(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SpatialDirectorPacket",
            display_name="SpatialDirector Packet",
            category=CATEGORY,
            description="Splits a TAKE_PACKET copied from SceneForge into the artistic prompt, the metric staging "
                        "resolved in SceneForge and a compact spatial brief, and joins the prompt and the brief for "
                        "the storyboarder. Characters are not animated and no camera is resolved.",
            inputs=[
                io.String.Input("take_packet", multiline=True, default="",
                                tooltip="The whole text copied with COPY TAKE PACKET in SceneForge: scene lock, "
                                        "take prompt and take packet JSON."),
            ],
            outputs=[
                io.String.Output(display_name="PROMPT", tooltip="Semantic Compiler Input V4, including the original artistic prompt."),
                io.String.Output(display_name="SCENE_JSON"),
                io.String.Output(display_name="SPATIAL_BRIEF"),
                io.Float.Output(display_name="DURATION"),
                io.String.Output(display_name="DIAGNOSTICS"),
                io.String.Output(display_name="STORYBOARD_INPUT",
                                 tooltip="PROMPT followed by SPATIAL BRIEF inside [SPATIAL BRIEF] tags; connect it "
                                         "to LLMPromptStudio's user_prompt."),
            ],
        )

    @classmethod
    def execute(cls, take_packet) -> io.NodeOutput:
        packet, scene, sections = parse_packet(take_packet)
        report = packet_diagnostics(packet, scene, sections)
        prompt = artistic_prompt(**sections)
        brief = spatial_brief(packet, scene)
        output_scene = scene
        if scene.get("scene_type") in ("SPACE", "SURFACE"):
            output_scene = dict(scene)
            output_scene["scene_scope"] = [packet.get("project_id"), packet.get("scene_id")]
        return io.NodeOutput(
            prompt,
            resolved_scene_json(output_scene),
            brief,
            packet_duration(packet),
            report,
            storyboard_input(prompt, brief, sections['take']),
            ui=ui.PreviewText(report),
        )


def _jit_matches(packet, masks, frames, source_key=None):
    if not isinstance(packet, JitWorldPacket) or not isinstance(masks, SpatialMaskPacket) or frames is None:
        return False
    try:
        doc = packet.unpack()
        return (doc['status'] == 'ready' and doc['source_key'] == masks.source_key
                and (source_key is None or doc['source_key'] == source_key)
                and doc['authored_count'] == masks.authored_count and doc['h3_aligned_count'] == masks.aligned_count
                and doc['width'] == masks.width == frames.shape[2] and doc['height'] == masks.height == frames.shape[1]
                and doc['h3_aligned_count'] == frames.shape[0] and doc['fps'] == masks.fps == 24)
    except (ValueError, KeyError, TypeError, IndexError):
        return False


class SpatialDirectorRender(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SpatialDirectorRender",
            display_name="SpatialDirector Render",
            category=CATEGORY,
            description="Reads the storyboarder's [CAMERA JSON] in metric, subject_relative or ots mode, applies the "
                        "take-relative character turns and moves, projects the metric scene from SCENE_JSON at 24 fps "
                        "and writes the computed composition of each shot, then renders the same geometry as a "
                        "640x360 graybox previs at 24 fps. Movement uses safe A* routes and plausible walking speed. "
                        "DEBUG_DATA carries the same staging, trajectories and cameras to SpatialDirector Debug Map.",
            inputs=[
                io.String.Input("storyboard_result", display_name="STORYBOARD_RESULT", multiline=True, default="",
                                tooltip="The storyboarder's full answer: the artistic prompt plus the "
                                        "[CAMERA JSON] block."),
                io.String.Input("scene_json", display_name="SCENE_JSON", default="",
                                tooltip="SCENE_JSON from SpatialDirector Packet."),
                io.Float.Input("duration", display_name="DURATION", default=0.0, min=0.0, step=0.1,
                               tooltip="Take duration in seconds, from SpatialDirector Packet."),
                io.Boolean.Input("debug_log", display_name="DEBUG LOG", optional=True, default=False,
                                 label_on="ON", label_off="OFF",
                                 tooltip="OFF by default. ON writes cache_debug.log next to this custom node: "
                                         "an sha256 of each input, which input changed, the result cache key, "
                                         "HIT or MISS, an sha256 of every output and the timings. It never "
                                         "changes the frames, the other outputs or the cache key."),
                io.Boolean.Input("gpu_acceleration", display_name="GPU ACCELERATION", optional=True,
                                 default=False, label_on="ON", label_off="OFF",
                                 tooltip="Accelerate spatial rasterization using NVIDIA CUDA."),
                io.Boolean.Input("report_object_occlusion", display_name="OBJECT OCCLUSION",
                                 optional=True, default=False, label_on="ON", label_off="OFF",
                                 tooltip="ON adds object occlusion status, visible-pixel counts and occluders. "
                                         "Visible composition always uses the scene ID buffer."),
                io.Boolean.Input("full_spatial_context", display_name="FULL SPATIAL CONTEXT",
                                 optional=True, default=True, label_on="ON", label_off="OFF",
                                 tooltip="Preserve complete scene geometry and spatial relationships, including off-frame objects."),
                io.Boolean.Input("ascii_spatial_map", display_name="ASCII SPATIAL MAP",
                                 optional=True, default=False, label_on="ON", label_off="OFF",
                                 tooltip="ON adds the symbolic world map, entity registry, relation graph and per-shot "
                                         "screen maps to PROMPT. It does not change the render, the cameras or the "
                                         "spatial analysis."),
                io.Boolean.Input("contrast_previs", display_name="CONTRAST PREVIS", optional=True, default=False,
                                 label_on="ON", label_off="OFF",
                                 tooltip="High-contrast spatial visualization for video reference conditioning."),
                io.Float.Input("perspective", display_name="PERSPECTIVE", optional=True,
                               default=PERSPECTIVE_DEFAULT, min=0.0, max=100.0, step=0.25,
                               tooltip="0 is a rectilinear perspective, 100 an extreme wide-angle fisheye. "
                                       "Limits the field of view of Smart Camera Placement."),
                io.Boolean.Input("peripheral_vision", display_name="PERIPHERAL VISION",
                                 optional=True, default=True, label_on="ON", label_off="OFF",
                                 tooltip="ON adds virtual off-frame spatial context to COMPILER_INPUT; the real camera and previs stay unchanged."),
                io.Int.Input("peripheral_horizontal", display_name="PERIPHERAL HORIZONTAL (°)", optional=True,
                             default=0, min=0, max=90, step=1,
                             tooltip="Extra angle added to both left and right settings, capped at 90 degrees per side."),
                io.Int.Input("peripheral_left", display_name="PERIPHERAL LEFT (°)", optional=True,
                             default=DEFAULT_PERIPHERAL_HORIZONTAL, min=0, max=90, step=1,
                             tooltip="Additional analysis angle on the left side of the camera."),
                io.Int.Input("peripheral_right", display_name="PERIPHERAL RIGHT (°)", optional=True,
                             default=DEFAULT_PERIPHERAL_HORIZONTAL, min=0, max=90, step=1,
                             tooltip="Additional analysis angle on the right side of the camera."),
                io.Int.Input("peripheral_vertical", display_name="PERIPHERAL VERTICAL (°)", optional=True,
                             default=DEFAULT_PERIPHERAL_VERTICAL, min=0, max=90, step=1,
                             tooltip="Additional analysis angle on each vertical side of the calibrated camera frame."),
                io.Int.Input("proxy_opacity", display_name="PROXY OPACITY (%)", optional=True,
                             default=75, min=0, max=100, step=1,
                             tooltip="Opacity of approximate OPEN and CUSTOM proxy faces in PREVIS only."),
                io.Int.Input("proxy_edge_width", display_name="PROXY EDGE WIDTH (px)", optional=True,
                             default=4, min=1, max=12, step=1,
                             tooltip="Width of black OPEN and CUSTOM proxy edges in PREVIS pixels."),
                io.String.Input("original_take", display_name="ORIGINAL TAKE", optional=True, multiline=True, default="",
                                tooltip="Original SceneForge take for authored appearance and performance."),
                io.String.Input("reference_metadata", display_name="REFERENCE METADATA", optional=True, multiline=True, default="",
                                tooltip='Optional JSON declaring references, e.g. {"video":{"number":1},"audio":{"number":1,"role":"voice timbre"}}.'),
                io.Boolean.Input(
                    "cinematic_motion",
                    display_name="CINEMATIC MOTION",
                    optional=True,
                    default=False,
                    label_on="ON",
                    label_off="OFF",
                    tooltip="ON adds slow, validated world-space camera motion to truly static placed shots "
                            "before PREVIS. OFF keeps the existing behaviour."),
                io.Int.Input(
                    "motion_strength",
                    display_name="MOTION STRENGTH (%)",
                    optional=True,
                    default=40,
                    min=0,
                    max=100,
                    step=5,
                    tooltip="Intensity of automatic camera motion; 0% keeps the existing behaviour."),
                io.Boolean.Input(
                    "wide_dolly_zoom",
                    display_name="WIDE DOLLY ZOOM",
                    optional=True,
                    default=False,
                    label_on="ON",
                    label_off="OFF",
                    tooltip="ON pulls the camera back and widens its lens to bring the whole cast into frame. "
                            "PERSPECTIVE is not used in this mode. DEBUG_DATA carries the same camera to "
                            "POVShift. OFF keeps the existing behaviour."),
                io.Int.Input(
                    "wide_dolly_amount",
                    display_name="WIDE DOLLY AMOUNT (%)",
                    optional=True,
                    default=100,
                    min=0,
                    max=100,
                    step=1,
                    tooltip="0% is the original camera, 100% the widest view the solver found. "
                            "DIAGNOSTICS lists the resulting distance and angle of every shot."),
            ],
            outputs=[
                io.String.Output(display_name="PROMPT"),
                io.String.Output(display_name="CAMERA_JSON"),
                io.String.Output(display_name="SPATIAL_TEXT"),
                io.String.Output(display_name="DIAGNOSTICS"),
                io.Image.Output(display_name="PREVIS_FRAMES",
                                tooltip="Graybox previs 24 fps, 640x360. RGB output pads the final authored frame "
                                        "to the smallest valid H3 17n+5 frame count. Camera and spatial-data "
                                        "timeline stays at the authored duration."),
                io.String.Output(display_name="COMPILER_INPUT",
                                 tooltip="PROMPT, the rendered edit JSON and SPATIAL_TEXT in tagged blocks for the "
                                         "final prompt compiler."),
                io.String.Output(display_name="DEBUG_DATA",
                                 tooltip="The staging, the character colours and every shot's camera as they were "
                                         "computed, for SpatialDirector Debug Map. It is diagnostic only and does "
                                         "not change the take."),
                io.String.Output(display_name="SPATIAL_FACTS_JSON",
                                 tooltip="Versioned structured spatial-facts contract for the H3 compiler's "
                                         "Semantic Compiler V2.0. It carries resolved geometry, cameras, screen "
                                         "facts, visibility and timing; it contains no model instructions."),
                io.String.Output(display_name="RESOLVED_CINEMATIC_SCENE",
                                 tooltip="Resolved scene for the downstream cinematic prompt compiler."),
                SPATIAL_MASKS_TYPE.Output(
                    "spatial_masks", display_name="SPATIAL_MASKS",
                    tooltip="Immutable uint8 per-frame native Picture code map of explicitly bound "
                            "wall surfaces, read from the same previs raster pass. 0 = no wall "
                            "control, 1..9 = native MiniMax H3 Picture ordinal."),
                JIT_WORLD_TYPE.Output("jit_world_data", display_name="JIT_WORLD_DATA",
                    tooltip="Authored camera poses and visible object bounds for JiT-World."),
            ],
        )

    @classmethod
    def execute(cls, storyboard_result, scene_json, duration, debug_log=False, report_object_occlusion=False, contrast_previs=False, perspective=PERSPECTIVE_DEFAULT, full_spatial_context=True, peripheral_vision=True, strict_visibility=None, peripheral_horizontal=DEFAULT_PERIPHERAL_HORIZONTAL, peripheral_vertical=DEFAULT_PERIPHERAL_VERTICAL, peripheral_left=None, peripheral_right=None, proxy_opacity=75, proxy_edge_width=4, gpu_acceleration=False, ascii_spatial_map=False, original_take='', reference_metadata='', cinematic_motion=False, motion_strength=40, wide_dolly_zoom=False, wide_dolly_amount=100) -> io.NodeOutput:
        arguments = dict(locals())
        arguments.pop('cls')
        arguments.pop('gpu_acceleration')
        import warnings
        from .raster_backend import raster_session, CudaBackendError
        from .ray_engine import ray_session
        from .frame_pool import pool_session
        backend = None
        try:
            with raster_session(gpu_acceleration) as backend:
                # A CUDA raster session belongs to this process; its frames stay here.
                with ray_session(backend) as rays, pool_session(backend is None):
                    try:
                        return cls._execute(**arguments)
                    finally:
                        rays.report()
        except CudaBackendError as exc:
            if backend is not None:
                for cache, key in backend.cache_entries:
                    cache.discard(key)
            warnings.warn(f'SpatialDirector CUDA failed; retrying on CPU: {exc}', RuntimeWarning)
            with raster_session(False) as backend:
                with ray_session(backend) as rays, pool_session():
                    try:
                        return cls._execute(**arguments)
                    finally:
                        rays.report()

    @classmethod
    def _execute(cls, storyboard_result, scene_json, duration, debug_log=False, report_object_occlusion=False, contrast_previs=False, perspective=PERSPECTIVE_DEFAULT, full_spatial_context=True, peripheral_vision=True, strict_visibility=None, peripheral_horizontal=DEFAULT_PERIPHERAL_HORIZONTAL, peripheral_vertical=DEFAULT_PERIPHERAL_VERTICAL, peripheral_left=None, peripheral_right=None, proxy_opacity=75, proxy_edge_width=4, ascii_spatial_map=False, original_take='', reference_metadata='', cinematic_motion=False, motion_strength=40, wide_dolly_zoom=False, wide_dolly_amount=100) -> io.NodeOutput:
        from .raster_backend import active_performance, track_cache
        performance = active_performance()
        trace = begin_render(debug_log, cls, storyboard_result, scene_json, duration, report_object_occlusion, contrast_previs, perspective, full_spatial_context, peripheral_vision, proxy_opacity, proxy_edge_width)
        cache_key = PREVIS_RESULT.key(storyboard_result, scene_json, duration, report_object_occlusion, contrast_previs, full_spatial_context, peripheral_vision, perspective=perspective, peripheral_horizontal=peripheral_horizontal, peripheral_vertical=peripheral_vertical, peripheral_left=peripheral_left, peripheral_right=peripheral_right, proxy_opacity=proxy_opacity, proxy_edge_width=proxy_edge_width, ascii_spatial_map=ascii_spatial_map, cinematic_motion=cinematic_motion, motion_strength=motion_strength,
                                   wide_dolly_zoom=wide_dolly_zoom, wide_dolly_amount=wide_dolly_amount)
        try:
            from .resolved_cinematic_scene import RCS_VERSION
        except Exception:
            logging.exception('SpatialDirector: failed to load RCS version')
            RCS_VERSION = 'unavailable'
        cache_key = hashlib.sha256(json.dumps(
            [cache_key, original_take, reference_metadata, RCS_VERSION, disk_cache.code_fingerprint()],
            ensure_ascii=False).encode('utf-8')).hexdigest()
        base_key = PREVIS_BASE.key(storyboard_result, scene_json, duration, False, contrast_previs, True,
                                   perspective=perspective, proxy_opacity=proxy_opacity, proxy_edge_width=proxy_edge_width,
                                   cinematic_motion=cinematic_motion, motion_strength=motion_strength,
                                   wide_dolly_zoom=wide_dolly_zoom, wide_dolly_amount=wide_dolly_amount)
        track_cache(PREVIS_RESULT, cache_key)
        cached = PREVIS_RESULT.get(cache_key)
        if cached is not None:
            # Never serve a cached result from before the RCS output existed, or
            # one whose RCS export failed: those would keep the scene text empty
            # until the process restarts.
            args = getattr(cached, 'args', ())
            if len(args) >= 11 and args[8] and _jit_matches(args[10], args[9], args[4], base_key):
                print('[SpatialDirector] RAM CACHE HIT: complete result')
                trace.cache_hit(cache_key, cached)
                return cached
        saved = disk_cache.load('result', cache_key, with_jit=True)
        if saved is not None:
            frames, masks, strings, jit = saved
            if isinstance(strings, list) and len(strings) == 8 and all(isinstance(item, str) for item in strings) and _jit_matches(jit, masks, frames, base_key):
                output = io.NodeOutput(*strings[:4], frames, *strings[4:], masks, jit,
                                       ui=ui.PreviewText(strings[3]))
                PREVIS_RESULT.put(cache_key, output)
                print('[SpatialDirector] DISK CACHE HIT: complete result')
                trace.cache_hit(cache_key, output)
                return output
        print('[SpatialDirector] CACHE MISS: no valid complete result for these inputs')
        trace.cache_miss(cache_key)
        disk_base_key = hashlib.sha256((base_key + disk_cache.code_fingerprint()).encode('ascii')).hexdigest()
        track_cache(PREVIS_BASE, base_key)
        base = PREVIS_BASE.get(base_key)
        context = None
        if base is not None and not _jit_matches(base.get('jit'), base.get('masks'), base.get('frames'), base_key):
            base = None
        if base is None:
            camera, prompt = read_camera(storyboard_result)
            from .camera import FPS
            from .frame_pool import MIN_ITEMS, active_pool
            if active_pool() is not None and duration * FPS >= MIN_ITEMS:
                active_pool().start()  # the workers load while the cameras are planned
            with performance.measure('Scene analysis and smart camera'):
                analysis = analyze_scene(read_scene(scene_json), camera, duration, perspective,
                                         cinematic_motion=cinematic_motion,
                                         motion_strength=motion_strength,
                                         wide_dolly_zoom=wide_dolly_zoom, wide_dolly_amount=wide_dolly_amount)
            if analysis["frame_count"] == 0:
                raise ValueError("SpatialDirector Render: DURATION is 0 or missing, so there are no previs frames "
                                 "to render.")
            camera_json = json.dumps(analysis["camera_document"], ensure_ascii=False, indent=2)
            report = diagnostics(analysis, len(storyboard_result), len(prompt), len(camera_json))
            if analysis.get("scene", {}).get("scene_type") in ("SPACE", "SURFACE") and any(entity.is_rigid for entity in analysis["entities"]):
                report += ("\nWARNING: open-scene semantic compiler outputs can still describe OBJECT subjects "
                           "as people and refer to a floor; do not use those descriptions as authoritative.")
            performance.count('Total frames', analysis['frame_count'])
            with performance.measure('Geometry preparation'):
                context = RenderContext(analysis)
            saved_base = disk_cache.load('frames', disk_base_key, with_jit=True)
            if saved_base is not None and not _jit_matches(saved_base[3], saved_base[1], saved_base[0], base_key):
                saved_base = None
            if saved_base is not None:
                frames, masks, _, jit = saved_base
                print('[SpatialDirector] DISK CACHE HIT: rendered frames and spatial masks')
            else:
                print('[SpatialDirector] CACHE MISS: rendered frames and spatial masks unavailable')
                with performance.measure('Previs render'):
                    frames, masks, jit = render_frames(
                        analysis, context=context, contrast_previs=contrast_previs,
                        proxy_opacity=proxy_opacity, proxy_edge_width=proxy_edge_width,
                        align_h3_grid=True, return_spatial_masks=True, source_key=base_key, return_jit_data=True)
            authored_count = len(analysis["frames"])
            expected_count = h3_aligned_previs_count(authored_count)
            if frames.shape[0] != expected_count:
                raise RuntimeError(
                    f"SpatialDirector Render: expected {expected_count} H3 previs frames "
                    f"for {authored_count} authored frames, got {frames.shape[0]}"
                )
            if not isinstance(masks, SpatialMaskPacket):
                raise RuntimeError("SpatialDirector Render: spatial mask packet was not produced")
            if (masks.authored_count != authored_count or masks.aligned_count != expected_count
                    or masks.width != frames.shape[2] or masks.height != frames.shape[1]
                    or masks.fps != 24 or masks.source_key != base_key
                    or masks.codes.shape != (expected_count, frames.shape[1], frames.shape[2])
                    or str(masks.codes.dtype) != "uint8" or str(frames.dtype) != "torch.float32"
                    or masks.codes.flags.writeable is not False):
                raise RuntimeError("SpatialDirector Render: spatial mask packet does not match the previs batch")
            if saved_base is None:
                track_cache(disk_cache, ('frames', disk_base_key))
                if _jit_matches(jit, masks, frames, base_key):
                    disk_cache.save('frames', disk_base_key, frames, masks, jit=jit)
            logging.info(
                "[SpatialDirector Render] H3 previs alignment: %d -> %d (+%d tail frames); "
                "authored timeline unchanged; spatial masks %s",
                authored_count, expected_count, expected_count - authored_count, masks.summary()
            )
            base = {"analysis": analysis, "prompt": prompt, "camera_json": camera_json, "report": report,
                    "frames": frames, "masks": masks, "jit": jit, "debug_data": debug_json(analysis, scene_json)}
            PREVIS_BASE.put(base_key, base)
        analysis = base["analysis"]
        description_key = PREVIS_DESCRIPTION.key(storyboard_result, scene_json, duration,
                                                 report_object_occlusion, False,
                                                 full_spatial_context, peripheral_vision=False,
                                                 perspective=perspective,
                                                 cinematic_motion=cinematic_motion,
                                                 motion_strength=motion_strength,
                                                 wide_dolly_zoom=wide_dolly_zoom, wide_dolly_amount=wide_dolly_amount)
        track_cache(PREVIS_DESCRIPTION, description_key)
        prepared = PREVIS_DESCRIPTION.get(description_key)
        if prepared is None:
            with performance.measure('Composition analysis'):
                # One call builds SPATIAL_TEXT inside the compact fact scope and returns the same
                # string in prepared['spatial'] for both the SPATIAL_TEXT output and the
                # [SPATIAL_TEXT] block of COMPILER_INPUT. Do not precompute it here: an early
                # call would measure the same relations outside the shared SpatialFactStore.
                prepared = prepare_compiler_input(base["prompt"], analysis, spatial=None, context=context,
                                                  report_object_occlusion=report_object_occlusion,
                                                  full_spatial_context=full_spatial_context,
                                                  strict_visibility=True, cache_peripheral_data=True, collect_compact=True)
            PREVIS_DESCRIPTION.put(description_key, prepared)
        text = prepared["spatial"]
        spatial_blocks = None
        with prepared['lock']:
            with performance.measure('Peripheral context'):
                peripheral = compact_peripheral_data(prepared, analysis, peripheral_vision,
                                                     peripheral_horizontal, peripheral_vertical,
                                                     peripheral_left, peripheral_right)
            with performance.measure('Prompt serialization'):
                if full_spatial_context and ascii_spatial_map:
                    # PROMPT already requests exactly the RCS v2.0 configuration:
                    # form the shared sections once and reuse them in both outputs.
                    compact, spatial_blocks = serialize_with_blocks(
                        base['prompt'], analysis, prepared['compact'], peripheral,
                        True, peripheral_vision,
                        report_object_occlusion=report_object_occlusion,
                        ascii_spatial_map=True)
                else:
                    compact = semantic_compiler_input(
                        base['prompt'], analysis, prepared['compact'], peripheral,
                        full_spatial_context, peripheral_vision,
                        report_object_occlusion=report_object_occlusion,
                        ascii_spatial_map=ascii_spatial_map)
                    # The reconstruction layer is always the complete shared
                    # serialization, independent of the PROMPT switches.
                    try:
                        spatial_blocks = spatial_context_blocks(
                            analysis, prepared['compact'], peripheral, True, peripheral_vision,
                            report_object_occlusion=report_object_occlusion,
                            ascii_spatial_map=True)
                    except Exception as exc:
                        logging.exception('SpatialDirector: detailed spatial context failed')
                        spatial_blocks = None
                        warnings.warn('SpatialDirector: detailed spatial context unavailable: '
                                      f'{type(exc).__name__}: {exc}', RuntimeWarning)
            full = finish_compiler_input(prepared, analysis, peripheral_vision,
                                         peripheral_horizontal, peripheral_vertical,
                                         peripheral_left, peripheral_right, peripheral_data=peripheral)
        from .semantic_v2 import COMPILER_VERSION, SCHEMA as SEMANTIC_SCHEMA
        from .semantic_v2.contract import contract_from_snapshot, contract_with_context, dump_contract
        from .semantic_v2.extract import build_registry
        from .semantic_v2.registry_digest import registry_snapshot as canonical_snapshot
        registry_snapshot = None
        registry_contract_ok = False
        try:
            registry = build_registry(analysis, prepared['compact'], peripheral,
                                      prompt=base['prompt'], context=prepared['context'],
                                      report_object_occlusion=report_object_occlusion)
            # One canonical snapshot: it is the payload SPATIAL_FACTS_JSON carries and the
            # payload whose digest the RCS header declares. Both outputs come from these bytes.
            registry_snapshot = canonical_snapshot(registry)
            spatial_facts_json = dump_contract(contract_from_snapshot(registry_snapshot))
            registry_contract_ok = True
        except Exception as exc:
            logging.exception('SpatialDirector: SPATIAL_FACTS_JSON construction failed')
            # The legacy outputs must keep working even when a scene cannot be expressed
            # as a complete structured contract.  The compiler rejects this payload
            # explicitly instead of receiving a silently partial registry.
            warnings.warn(f'SpatialDirector: SPATIAL_FACTS_JSON unavailable: '
                          f'{type(exc).__name__}: {exc}', RuntimeWarning)
            spatial_facts_json = json.dumps({
                'schema': SEMANTIC_SCHEMA, 'compiler': COMPILER_VERSION,
                'generator': 'SpatialDirector Render',
                'error': f'{type(exc).__name__}: {exc}'}, ensure_ascii=False,
                separators=(',', ':'))
            registry = None
        resolved_cinematic_scene = ''
        rcs_complete = False
        structured_context_ready = False
        if registry is None:
            try:
                registry = build_registry(analysis, prepared['compact'], peripheral,
                                          prompt='', context=prepared['context'],
                                          report_object_occlusion=report_object_occlusion)
            except Exception:
                logging.exception('SpatialDirector RCS: registry-only rebuild failed')
                raise RuntimeError('SpatialDirector RCS unavailable: registry rebuild failed')
        if registry is None:
            logging.error('SpatialDirector RCS: registry rebuild returned no registry')
            raise RuntimeError('SpatialDirector RCS unavailable: registry rebuild returned no registry')
        if registry is not None and registry_snapshot is None:
            # SPATIAL_FACTS_JSON failed but the RCS still exports: form the one canonical
            # snapshot here so both outputs describe the same registry bytes.
            try:
                registry_snapshot = canonical_snapshot(registry)
            except Exception:
                logging.exception('SpatialDirector RCS: canonical registry snapshot failed')
                registry_snapshot = None
        if registry is not None:
            try:
                from .resolved_cinematic_scene import serialize as resolved_scene
                rcs = resolved_scene(registry, original_take=original_take, reference_metadata=reference_metadata,
                                     storyboard_text=base['prompt'], analysis=analysis,
                                     compact=prepared['compact'],
                                     spatial_context=spatial_blocks, peripheral=peripheral,
                                     report_object_occlusion=report_object_occlusion,
                                     peripheral_enabled=peripheral_vision,
                                     registry_snapshot=registry_snapshot)
                resolved_cinematic_scene = rcs.text
                if not isinstance(resolved_cinematic_scene, str) or not resolved_cinematic_scene.strip():
                    raise ValueError('full-state RCS export returned empty text')
                rcs_complete = rcs.context_status == 'COMPLETE'
                if rcs_complete and registry_contract_ok and rcs.structured_context is not None:
                    spatial_facts_json = dump_contract(contract_with_context(
                        registry_snapshot, rcs.structured_context, resolved_cinematic_scene))
                    structured_context_ready = True
                if rcs.diagnostics:
                    warnings.warn('SpatialDirector RCS: ' + ' '.join(rcs.diagnostics), RuntimeWarning)
            except Exception as exc:
                logging.exception('SpatialDirector RCS: full-state export failed')
                rcs_complete = False
                structured_context_ready = False
                first_error = f'{type(exc).__name__}: {exc}'
                try:
                    # The registry alone still yields the readable scene card, but it cannot
                    # carry the rendered frame states or screen maps. The result is marked
                    # CONTEXT STATUS: INCOMPLETE and is never cached as a complete export.
                    rcs = resolved_scene(registry, original_take=original_take,
                                         reference_metadata=reference_metadata,
                                         storyboard_text=base['prompt'])
                    resolved_cinematic_scene = rcs.text
                    if not isinstance(resolved_cinematic_scene, str) or not resolved_cinematic_scene.strip():
                        raise ValueError('registry-only RCS export returned empty text')
                    warnings.warn('SpatialDirector RCS full-state export failed ('
                                  + first_error + '); exported the registry-only scene with '
                                  'CONTEXT STATUS: INCOMPLETE instead.', RuntimeWarning)
                except Exception as fallback:
                    logging.exception('SpatialDirector RCS: registry-only export failed')
                    raise RuntimeError(f'SpatialDirector RCS unavailable: {first_error}; '
                                       f'registry-only fallback also failed: '
                                       f'{type(fallback).__name__}: {fallback}') from fallback
        if registry_contract_ok and not structured_context_ready:
            incomplete_contract = json.loads(spatial_facts_json)
            incomplete_contract['context_error'] = 'full resolved context could not be exported'
            spatial_facts_json = dump_contract(incomplete_contract)
        output = io.NodeOutput(compact, base["camera_json"], text, base["report"], base["frames"],
                               full,
                               json.dumps({**json.loads(base["debug_data"]), "peripheral_vision": {
                                   "enabled": True,
                                   "left_deg": min(90, peripheral_horizontal + (peripheral_left or 0)),
                                   "right_deg": min(90, peripheral_horizontal + (peripheral_right or 0)),
                                   "vertical_deg": peripheral_vertical} if peripheral_vision else {"enabled": False}}, ensure_ascii=False, separators=(",", ":")),
                               spatial_facts_json,
                               resolved_cinematic_scene,
                               base["masks"], base["jit"],
                               ui=ui.PreviewText(base["report"]))
        if rcs_complete and _jit_matches(base["jit"], base["masks"], base["frames"], base_key):
            PREVIS_RESULT.put(cache_key, output)
            track_cache(disk_cache, ('result', cache_key))
            disk_cache.save('result', cache_key, output.args[4], output.args[9],
                            list(output.args[:4] + output.args[5:9]), jit=output.args[10])
        trace.computed(output)
        return output


class SpatialDirectorH3SpatialBinding(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SpatialDirectorH3SpatialBinding",
            display_name="SpatialDirector H3 Spatial Binding",
            category=CATEGORY,
            description="Thin adapter over the installed BFS H3 Reference Attention Binding "
                        "(Experimental). Applies masked native-Picture gains only where the "
                        "previs shows an explicitly bound wall surface. READ-ONLY branches of "
                        "the same MiniMax H3 Reference to Video AutoCache positive and latent "
                        "are validated before sampling; the original conditioning and latent "
                        "are never changed.",
            inputs=[
                io.Model.Input("model", tooltip="MODEL after BFS MiniMax H3 TARA."),
                SPATIAL_MASKS_TYPE.Input(
                    "spatial_masks",
                    tooltip="SPATIAL_MASKS from SpatialDirector Render."),
                io.Conditioning.Input(
                    "positive",
                    tooltip="Read-only reference to the positive output of the same MiniMax H3 "
                            "Reference to Video AutoCache; only native Picture/Video ordinals, "
                            "duration and frame count are inspected."),
                io.Latent.Input(
                    "latent",
                    tooltip="Read-only reference to the latent output of the same AutoCache; "
                            "only H3 frame count and target size are inspected."),
                io.Boolean.Input("enabled", default=True, label_on="ON", label_off="OFF"),
                io.Float.Input("strength", default=1.25, min=1.0, max=4.0, step=0.05),
            ],
            outputs=[
                io.Model.Output(display_name="MODEL"),
                io.String.Output(display_name="DIAGNOSTICS"),
            ],
        )

    @classmethod
    def execute(cls, model, spatial_masks, positive, latent, enabled=True, strength=1.25):
        result, report = apply_wall_bindings(
            model, spatial_masks, positive, latent, enabled, strength)
        return io.NodeOutput(result, report, ui=ui.PreviewText(report))


class SpatialDirectorDebugMap(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SpatialDirectorDebugMap",
            display_name="SpatialDirector Debug Map",
            category=CATEGORY,
            description="Draws the metric staging from above, the character colours of the previs and every "
                        "shot's camera on one interactive map. It reads DEBUG_DATA from SpatialDirector Render, "
                        "recomputes nothing and leaves the take untouched.",
            is_output_node=True,
            inputs=[
                io.String.Input("debug_data", display_name="DEBUG_DATA", default="",
                                tooltip="DEBUG_DATA from SpatialDirector Render."),
            ],
            outputs=[],
        )

    @classmethod
    def execute(cls, debug_data) -> io.NodeOutput:
        return io.NodeOutput(ui={"spatial_debug": [read_debug_data(debug_data)]})


class SpatialDirectorExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        from .jit_h3_node import SpatialDirectorJiTH3Adapter
        return [SpatialDirectorPacket, SpatialDirectorRender, SpatialDirectorH3SpatialBinding,
                SpatialDirectorDebugMap, SpatialDirectorH3Compiler, SpatialDirectorJiTH3Adapter]


async def comfy_entrypoint() -> SpatialDirectorExtension:
    return SpatialDirectorExtension()
