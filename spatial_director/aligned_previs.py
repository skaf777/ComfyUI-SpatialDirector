"""Aligned previs conditioning for MiniMax H3.

The control previs is packed as a MiniMax H3 *video* reference block whose latent geometry is
identical to the target video latent, so the stock ``PackedLayout`` gives the control tokens and
the target video tokens the same spatial RoPE coordinates and a constant positive temporal
offset. That is the ``aligned-video`` mechanism of LynnReal Omni 2.

Technical idea and the checked invariants come from LynnReal's
``lynnreal-omni/model/conditioning.py`` (``aligned_pixels()`` and ``aligned_rope_offsets()``).
This is an independent implementation on top of the already installed ComfyUI MiniMax H3 code:
no LynnReal source is copied, no LynnReal native runtime, Diffusers or extra Python environment
is used, and ``comfy_extras/nodes_minimax_h3.py`` and ``comfy/ldm/minimax/model.py`` are not
modified. Without ``ALIGNED PREVIS`` the node is the stock reference node.
"""

import logging
import math
from functools import lru_cache

import torch

import node_helpers
from comfy_api.latest import io

CATEGORY = "SpatialDirector"
HEADER = "[SpatialDirector Aligned Previs]"

# the previs is authored at 24 fps on the same clock as the target video
PREVIS_FPS = 24
# the Qwen presentation keeps the stock reference-node sampling rate
QWEN_FPS = 2
# source frames the previs may be short by before the gap counts as a real mismatch:
# snapping to the H3 17k+5 grid costs at most 16 frames, so one 17-frame block is tolerated
MAX_PADDED_FRAMES = 17
# relative difference between the previs and the target aspect ratio
ASPECT_WARNING_RATIO = 0.05
ASPECT_ERROR_RATIO = 0.35
H3_LATENT_CHANNELS = 24
# frames resized per chunk; only one chunk of pixels is ever float32 at a time
RESIZE_CHUNK = 8


@lru_cache(maxsize=1)
def _h3():
    """The installed MiniMax H3 nodes; imported lazily so this module stays cheap to import."""
    import comfy_extras.nodes_minimax_h3 as module

    return module


def _max_resolution():
    try:
        import nodes as comfy_nodes

        return comfy_nodes.MAX_RESOLUTION
    except Exception:  # pragma: no cover - ComfyUI always provides it
        return 16384


def target_geometry(width, height, length):
    """The stock H3 temporal grid for one request.

    Uses the installed ``temporal_shape``/``_empty_av_latent`` helpers instead of repeating the
    17k+5 formula, and returns the empty AV latent the sampler will start from.
    """
    h3 = _h3()
    latent, frame_count = h3._empty_av_latent(width, height, length)
    video, audio = latent["samples"].unbind()
    return {
        "latent": latent,
        "frame_count": int(frame_count),
        "latent_t": int(video.shape[2]),
        "latent_h": int(video.shape[3]),
        "latent_w": int(video.shape[4]),
        "audio_t": int(audio.shape[-1]),
    }


def aspect_ratio_note(source_width, source_height, width, height):
    """Diagnostics for a previs whose frame aspect does not match the generation canvas.

    A small difference (16:9 previs, 7:4 or 16:9 target) is scaled like LynnReal's
    ``aligned_pixels()``. A large one is refused instead of silently reshaped.
    """
    source = source_width / source_height
    target = width / height
    difference = abs(source / target - 1.0)
    if difference > ASPECT_ERROR_RATIO:
        raise ValueError(
            "{} the previs is {}x{} ({:.3f}:1) but the target canvas is {}x{} ({:.3f}:1); "
            "a {:.0f}% aspect change would reshape the composition. Render the previs at the "
            "target aspect or set ALIGNED PREVIS to OFF.".format(
                HEADER, source_width, source_height, source, width, height, target, difference * 100.0))
    if difference > ASPECT_WARNING_RATIO:
        return "previs aspect {:.3f}:1 scaled to {:.3f}:1 ({:.1f}% difference)".format(
            source, target, difference * 100.0)
    return ""


def aligned_pixels(frames, frame_count, width, height):
    """The previs on the target raster: exact frame count, target resolution, unchanged colour.

    * the whole previs is used in its own order, one previs frame per target frame;
    * a previs that is short of the H3 grid is padded with copies of its last frame;
    * a previs that is longer is trimmed at the end;
    * the resize is bilinear with antialias, as in LynnReal ``aligned_pixels()``, and no crop,
      letterbox or aspect change is applied;
    * colour is untouched: three channels in, three channels out, clamped to [0, 1].
    """
    if frames.ndim != 4:
        raise ValueError("{} the control previs must be an IMAGE batch".format(HEADER))
    source = int(frames.shape[0])
    if source < 1:
        raise ValueError("{} the control previs has no frames".format(HEADER))
    frame_count = int(frame_count)
    if frame_count < 1:
        raise ValueError("{} the target video has no frames".format(HEADER))
    if frame_count > source and frame_count - source > MAX_PADDED_FRAMES:
        raise ValueError(
            "{} the previs has {} frames but the target video needs {} ({} missing, more than the "
            "{}-frame H3 grid snap). Render the previs for the requested duration instead of "
            "padding it with {} repeated frames.".format(
                HEADER, source, frame_count, frame_count - source, MAX_PADDED_FRAMES,
                frame_count - source))

    channels = min(3, int(frames.shape[-1]))
    out = torch.empty((frame_count, height, width, channels), dtype=torch.float32)
    resize = (int(frames.shape[1]), int(frames.shape[2])) != (height, width)
    with torch.no_grad():
        for start in range(0, frame_count, RESIZE_CHUNK):
            stop = min(start + RESIZE_CHUNK, frame_count)
            # the last source frame covers every padded slot, exactly like LynnReal's index clip
            indices = torch.arange(start, stop).clamp(max=source - 1)
            part = frames[indices][..., :channels].movedim(-1, 1).to(torch.float32)
            if resize:
                part = torch.nn.functional.interpolate(
                    part, size=(height, width), mode="bilinear", align_corners=False, antialias=True)
            out[start:stop] = part.movedim(1, -1).clamp_(0.0, 1.0)
    return out


def _patch_rows(latent_t, latent_h, latent_w):
    return int(latent_t) * (int(latent_h) // 2) * (int(latent_w) // 2)


def _visual_spans(ref_blocks, keyframes, frame_rows):
    """Visual conditioning rows of the packed sequence, in the order ``PackedLayout`` emits them."""
    spans = []
    offset = 0
    for index, keyframe in enumerate(keyframes):
        latent = keyframe.get("latent")
        if latent is None:
            continue
        rows = int(latent.shape[2]) * frame_rows
        spans.append(("keyframe", index, offset, rows))
        offset += rows
    for index, block in enumerate(ref_blocks):
        kind = block["kind"]
        if kind == "image":
            rows = (int(block["latent_h"]) // 2) * (int(block["latent_w"]) // 2)
        elif kind in ("video", "video_audio"):
            rows = _patch_rows(block["latent_t"], block["latent_h"], block["latent_w"])
        else:
            continue
        spans.append(("ref", index, offset, rows))
        offset += rows
    return spans, offset


def verify_aligned_packing(ref_blocks, control_index, text_len, video_latent, audio_latent, keyframes=None):
    """Check the real ``PackedLayout`` the model builds from these references.

    The layout is constructed with the same arguments ``MiniMaxH3.extra_conds()`` uses, and the
    conditioning rows come from the real ``MiniMaxH3._cond_latents()``. Raises on any violation
    of the aligned-video contract; returns the measurements the console report prints.
    """
    from comfy.ldm.minimax.model import PackedLayout
    from comfy.model_base import MiniMaxH3

    keyframes = list(keyframes or [])
    shape = tuple(int(v) for v in video_latent.shape)
    audio_t = int(audio_latent.shape[-1])
    # extra_conds rounds the patch grid up to the DiT's 2x2 patch
    padded_h = (shape[3] + 1) // 2 * 2
    padded_w = (shape[4] + 1) // 2 * 2
    frame_rows = (padded_h // 2) * (padded_w // 2)

    layout = PackedLayout(int(text_len), shape[2], padded_h, padded_w, audio_t,
                          keyframes=keyframes, refs=ref_blocks)
    payload = MiniMaxH3._cond_latents(keyframes, ref_blocks)

    spans, visual_rows = _visual_spans(ref_blocks, keyframes, frame_rows)
    condition_video_rows = int((~layout.img_update).sum())
    if visual_rows != condition_video_rows:
        raise ValueError(
            "{} the visual reference rows ({}) do not match the packed conditioning rows ({})."
            .format(HEADER, visual_rows, condition_video_rows))

    encoded_rows = sum(_patch_rows(z.shape[2], z.shape[3], z.shape[4])
                       for z in payload["cond_video_latents"])
    if encoded_rows != condition_video_rows:
        raise ValueError(
            "{} the encoded reference latents cover {} rows, the packed layout expects {}."
            .format(HEADER, encoded_rows, condition_video_rows))

    control = next((span for span in spans if span[0] == "ref" and span[1] == control_index), None)
    if control is None:
        raise ValueError("{} the control reference has no visual conditioning block.".format(HEADER))

    start, stop, kind = layout.segments[-1]
    if kind != "video":
        raise ValueError("{} the packed target video is not the last sequence segment.".format(HEADER))
    target_rows = torch.arange(start, stop)
    n_target = stop - start
    if n_target != _patch_rows(shape[2], padded_h, padded_w):
        raise ValueError(
            "{} the packed target video covers {} rows, the target latent needs {}."
            .format(HEADER, n_target, _patch_rows(shape[2], padded_h, padded_w)))
    # img_update/img_pos are indexed by video row, img_pos holds the absolute token index of each row
    if int(layout.img_pos.numel()) != int(layout.img_update.numel()):
        raise ValueError("{} the packed video rows and update flags disagree.".format(HEADER))
    if not torch.equal(layout.img_pos[-n_target:], target_rows):
        raise ValueError(
            "{} the target denoising rows are not the last rows of the packed sequence.".format(HEADER))
    target_update = layout.img_update[-n_target:]

    row_start, row_stop = int(control[2]), int(control[2]) + int(control[3])
    control_rows = layout.img_pos[row_start:row_stop]
    control_update = layout.img_update[row_start:row_stop]
    if control_rows.numel() != _patch_rows(shape[2], padded_h, padded_w):
        raise ValueError(
            "{} the control covers {} video tokens, the target video needs {}; the previs must "
            "cover the complete target latent canvas.".format(
                HEADER, control_rows.numel(), _patch_rows(shape[2], padded_h, padded_w)))
    if int(control_rows[0]) + int(control[3]) != int(control_rows[-1]) + 1:
        raise ValueError("{} the control tokens are not one contiguous conditioning block.".format(HEADER))
    if int(control_rows[-1]) >= int(target_rows[0]):
        raise ValueError(
            "{} the control tokens overlap the target denoising sequence.".format(HEADER))

    if bool(control_update.any()):
        raise ValueError("{} control tokens must never be denoised (img_update=False).".format(HEADER))
    if not bool(target_update.all()):
        raise ValueError("{} target video tokens must be denoised (img_update=True).".format(HEADER))

    control_positions = layout.position_ids[control_rows]
    target_positions = layout.position_ids[target_rows]
    if control_positions.shape != target_positions.shape:
        raise ValueError(
            "{} control RoPE positions {} and target RoPE positions {} differ in shape."
            .format(HEADER, tuple(control_positions.shape), tuple(target_positions.shape)))
    if not torch.equal(control_positions[:, 1:], target_positions[:, 1:]):
        raise ValueError(
            "{} control and target tokens have different spatial RoPE coordinates.".format(HEADER))
    delta = target_positions[:, 0] - control_positions[:, 0]
    if float(delta[0]) <= 0.0:
        raise ValueError(
            "{} the control must sit a positive time offset ahead of the target, got {}."
            .format(HEADER, float(delta[0])))
    if not torch.allclose(delta, delta[:1], atol=1e-9, rtol=0):
        raise ValueError(
            "{} the control time offset is not constant: {:.9f} .. {:.9f}."
            .format(HEADER, float(delta.min()), float(delta.max())))

    if audio_t > 0:
        if int(control_rows[-1]) >= int(layout.audio_pos[-audio_t * 2]):
            raise ValueError(
                "{} the control rows run into the target audio segment.".format(HEADER))
        if not bool(layout.audio_update[-audio_t * 2:].all()):
            raise ValueError("{} target audio tokens must be denoised.".format(HEADER))
        reference_audio_rows = sum(2 * int(block.get("ref_audio_t") or 0) for block in ref_blocks)
        reference_audio_rows += sum(2 * int(keyframe["audio_latent"].shape[-1]) for keyframe in keyframes
                                    if keyframe.get("audio_latent") is not None)
        if int(layout.audio_pos.numel()) != audio_t * 2 + reference_audio_rows:
            raise ValueError(
                "{} the packed audio rows ({}) do not match the target {} plus the reference {}."
                .format(HEADER, int(layout.audio_pos.numel()), audio_t * 2, reference_audio_rows))

    return {
        "layout": layout,
        "control_tokens": int(control[3]),
        "target_tokens": int(stop - start),
        "control_latent": tuple(int(v) for v in ref_blocks[control_index]["latent"].shape),
        "temporal_offset": float(delta[0]),
        "condition_video_rows": condition_video_rows,
        "audio_rows": audio_t * 2,
    }


def console_report(control_index, source_frames, target_frames, padded, source_size, target_size,
                   verification, reference_count, note="", status="ALIGNED"):
    lines = [
        HEADER,
        "  Control reference: Video {}".format(control_index),
        "  Source frames: {}".format(source_frames),
        "  Target frames: {}".format(target_frames),
        "  Padded frames: {}".format(padded),
        "  Source resolution: {}x{}".format(*source_size),
        "  Target resolution: {}x{}".format(*target_size),
        "  Control latent shape: {}".format(verification["control_latent"]),
        "  Target latent shape: {}".format(verification["target_latent"]),
        "  Control token count: {}".format(verification["control_tokens"]),
        "  Target token count: {}".format(verification["target_tokens"]),
        "  Spatial RoPE match: PASS",
        "  Temporal offset: {:.6f}".format(verification["temporal_offset"]),
        "  Temporal RoPE match: PASS",
        "  Reference count: {}".format(reference_count),
        "  Audio conditioning: preserved",
    ]
    if note:
        lines.append("  Note: {}".format(note))
    lines.append("  Status: {}".format(status))
    return "\n".join(lines)


class SpatialDirectorAlignedPrevis(io.ComfyNode):
    """MiniMax H3 reference-to-video with the SpatialDirector previs as frame-aligned control."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SpatialDirectorAlignedPrevis",
            display_name="SpatialDirector Aligned Previs",
            category=CATEGORY,
            description="<Picture i> / <Video k> / <Audio j> reference conditioning for MiniMax H3, with the "
                        "SpatialDirector previs packed as an aligned frame control for one reference video. "
                        "The control covers the complete target latent canvas and keeps a constant positive "
                        "RoPE time offset to the generated video. ALIGNED PREVIS OFF is the stock reference node.",
            inputs=[
                io.Clip.Input("clip"),
                io.Vae.Input("vae", optional=True,
                             tooltip="Video VAE. Without it reference images/videos only condition the text encoder."),
                io.Vae.Input("audio_vae", optional=True,
                             tooltip="Audio VAE. Without it reference audio only conditions the text encoder."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Int.Input("width", default=1344, min=32, max=_max_resolution(), step=32),
                io.Int.Input("height", default=768, min=32, max=_max_resolution(), step=32),
                io.Int.Input("length", default=124, min=5, max=3600, step=17,
                             tooltip="Frame count at 24 fps (124 = ~5s, trained range is ~124-362)"),
                io.Combo.Input("ref_image_size", options=["match", "max"], default="match",
                               tooltip="Reference image sizing. 'match' scales each ref (down only, keeping aspect) "
                                       "to the generation's pixel area; 'max' uses the reference pipeline's 2048px "
                                       "short edge for best identity fidelity."),
                io.Boolean.Input("aligned_previs", default=True, display_name="ALIGNED PREVIS",
                                 label_on="ON", label_off="OFF",
                                 tooltip="ON packs the selected reference video as a frame-aligned control previs "
                                         "covering the complete target latent canvas. OFF is the stock MiniMax H3 "
                                         "reference node."),
                io.Int.Input("previs_video_index", default=1, min=1, max=3, step=1,
                             display_name="PREVIS VIDEO INDEX",
                             tooltip="Which reference video is the control previs: 1 is <Video 1>."),
                io.Autogrow.Input("ref_images", optional=True,
                                  template=io.Autogrow.TemplatePrefix(
                                      input=io.Image.Input("ref_image",
                                                           tooltip="Reference image (downscaled to 2048 short edge if larger, never upscaled)"),
                                      prefix="ref_image_", min=0, max=9)),
                io.Autogrow.Input("ref_videos", optional=True,
                                  template=io.Autogrow.TemplatePrefix(
                                      input=io.Image.Input("ref_video",
                                                           tooltip="Reference video frames at 24 fps (2-15s)"),
                                      prefix="ref_video_", min=0, max=3)),
                io.Autogrow.Input("ref_video_audios", optional=True,
                                  template=io.Autogrow.TemplatePrefix(
                                      input=io.Audio.Input("ref_video_audio",
                                                           tooltip="Soundtrack of the same-numbered reference video"),
                                      prefix="ref_video_audio_", min=0, max=3)),
                io.Autogrow.Input("ref_audios", optional=True,
                                  template=io.Autogrow.TemplatePrefix(
                                      input=io.Audio.Input("ref_audio", tooltip="Standalone reference audio"),
                                      prefix="ref_audio_", min=0, max=3)),
            ],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output()],
        )

    @classmethod
    def execute(cls, clip, prompt, width, height, length, ref_image_size="match", vae=None, audio_vae=None,
                ref_images=None, ref_videos=None, ref_video_audios=None, ref_audios=None,
                aligned_previs=True, previs_video_index=1) -> io.NodeOutput:
        arguments = dict(
            clip=clip, prompt=prompt, width=width, height=height, length=length,
            ref_image_size=ref_image_size, vae=vae, audio_vae=audio_vae, ref_images=ref_images,
            ref_videos=ref_videos, ref_video_audios=ref_video_audios, ref_audios=ref_audios)
        if not aligned_previs:
            # byte-identical to the stock node: nothing is measured, replaced or re-encoded
            return _h3().MiniMaxH3ReferenceToVideo.execute(**arguments)
        return cls._aligned(alignment=dict(aligned_previs=aligned_previs,
                                           previs_video_index=previs_video_index), **arguments)

    @classmethod
    def _aligned(cls, clip, prompt, width, height, length, ref_image_size, vae, audio_vae,
                 ref_images, ref_videos, ref_video_audios, ref_audios, alignment) -> io.NodeOutput:
        h3 = _h3()
        previs_video_index = int(alignment["previs_video_index"])
        if vae is None:
            raise ValueError("{} ALIGNED PREVIS needs the MiniMax H3 video VAE on the vae input.".format(HEADER))
        if getattr(vae, "latent_channels", H3_LATENT_CHANNELS) != H3_LATENT_CHANNELS:
            raise ValueError("{} the vae input is not a MiniMax H3 video VAE ({} latent channels).".format(
                HEADER, getattr(vae, "latent_channels", "unknown")))

        videos = [(name, frames) for name, frames in (ref_videos or {}).items() if frames is not None]
        if not videos:
            raise ValueError(
                "{} ALIGNED PREVIS is ON but no reference video is connected. Connect PREVIS_FRAMES to "
                "ref_video_1 or set ALIGNED PREVIS to OFF.".format(HEADER))
        if not 1 <= previs_video_index <= len(videos):
            raise ValueError(
                "{} PREVIS VIDEO INDEX {} is outside the {} connected reference video(s).".format(
                    HEADER, previs_video_index, len(videos)))
        control_name, control_frames = videos[previs_video_index - 1]
        control_soundtrack = (ref_video_audios or {}).get(
            "ref_video_audio_" + control_name.rsplit("_", 1)[-1])
        if control_soundtrack is not None:
            raise ValueError(
                "{} Video {} is the silent control previs but ref_video_audio_{} is connected. Disconnect "
                "the previs soundtrack; reference audio stays on ref_audio_N.".format(
                    HEADER, previs_video_index, control_name.rsplit("_", 1)[-1]))

        geometry = target_geometry(width, height, length)
        frame_count = geometry["frame_count"]
        target_video, target_audio = geometry["latent"]["samples"].unbind()

        source_frames, source_height, source_width = (
            int(control_frames.shape[0]), int(control_frames.shape[1]), int(control_frames.shape[2]))
        if source_frames < 1:
            raise ValueError("{} the control previs has no frames.".format(HEADER))
        if control_frames.shape[-1] < 3:
            raise ValueError("{} the control previs must have RGB channels.".format(HEADER))
        note = aspect_ratio_note(source_width, source_height, width, height)
        if note:
            logging.warning("%s %s", HEADER, note)
        if source_frames != frame_count:
            logging.info("%s control previs %s frames -> %s target frames (%s %s)",
                         HEADER, source_frames, frame_count,
                         abs(frame_count - source_frames), "padded" if source_frames < frame_count else "trimmed")

        try:
            pixels = aligned_pixels(control_frames, frame_count, width, height)
        except RuntimeError as error:  # host allocation failure
            if "memory" not in str(error).lower():
                raise
            raise ValueError(
                "{} out of host memory holding {} frames of {}x{} previs pixels. Lower the take length or the "
                "generation size; the control raster must not be reduced, it would break the spatial RoPE "
                "match.".format(HEADER, frame_count, width, height)) from error
        sample_idx = list(range(0, frame_count, PREVIS_FPS // QWEN_FPS))
        # advanced indexing already copies: the frozen Qwen frames survive `del pixels`
        qwen_frames = pixels[sample_idx]
        try:
            with torch.no_grad():
                control_latent = vae.encode(pixels)
        except torch.cuda.OutOfMemoryError as error:  # pragma: no cover - needs a real VAE
            raise ValueError(
                "{} out of memory encoding the {} frame previs at {}x{}. Lower the generation size or the "
                "take length; the control resolution must not be reduced, it would break the spatial RoPE "
                "match.".format(HEADER, frame_count, width, height)) from error
        finally:
            del pixels

        control_latent = control_latent.detach()
        if int(control_latent.shape[1]) != H3_LATENT_CHANNELS:
            raise ValueError("{} the VAE returned {} latent channels, MiniMax H3 needs {}.".format(
                HEADER, int(control_latent.shape[1]), H3_LATENT_CHANNELS))
        if tuple(int(v) for v in control_latent.shape[2:]) != tuple(int(v) for v in target_video.shape[2:]):
            raise ValueError(
                "{} the control latent {} does not cover the target latent canvas {}. The previs must align "
                "to the target frame grid and resolution.".format(
                    HEADER, tuple(int(v) for v in control_latent.shape[2:]),
                    tuple(int(v) for v in target_video.shape[2:])))

        ref_items = []    # Qwen presentation, in the stock order
        ref_blocks = []   # DiT payload, in the stock order
        control_block = None

        for image in (ref_images or {}).values():
            if image is None:
                continue
            height_px, width_px = image.shape[1], image.shape[2]
            if ref_image_size == "match":
                scale = min(1.0, math.sqrt((width * height) / (width_px * height_px)))
            else:
                scale = min(1.0, h3.REF_IMAGE_SHORT_EDGE / min(width_px, height_px))
            target_w = max(h3.CANVAS_MULTIPLE, round(width_px * scale / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)
            target_h = max(h3.CANVAS_MULTIPLE, round(height_px * scale / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)
            resized = h3._resize(image[:1], target_w, target_h, "disabled")
            ref_items.append({"type": "image", "data": resized})
            latent = vae.encode(resized)
            ref_blocks.append({"kind": "image", "latent_h": target_h // 16, "latent_w": target_w // 16,
                               "latent": latent})

        soundtracks = ref_video_audios or {}
        for position, (name, video_frames) in enumerate(videos, start=1):
            soundtrack = soundtracks.get("ref_video_audio_" + name.rsplit("_", 1)[-1])
            if position == previs_video_index:
                # aligned control: the same sequence for Qwen and for the VAE, no canvas adaptation
                ref_items.append({"type": "video", "data": qwen_frames,
                                  "timestamps": [i / float(QWEN_FPS) for i in range(len(sample_idx))]})
                control_block = {"kind": "video", "latent_t": int(control_latent.shape[2]),
                                 "latent_h": int(control_latent.shape[3]),
                                 "latent_w": int(control_latent.shape[4]),
                                 "ref_audio_t": 0, "latent": control_latent, "audio_latent": None}
                ref_blocks.append(control_block)
                continue

            video_h, video_w = video_frames.shape[1], video_frames.shape[2]
            canvas_w, canvas_h = h3.adapt_canvas(video_w, video_h)
            if video_w * video_h < canvas_w * canvas_h:
                canvas_w = max(h3.CANVAS_MULTIPLE, round(video_w / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)
                canvas_h = max(h3.CANVAS_MULTIPLE, round(video_h / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)
            frames = h3._resize(video_frames, canvas_w, canvas_h, "disabled")
            if frames.shape[0] > frame_count:
                frames = frames[:frame_count]
            count = frames.shape[0]
            if count < 5:
                raise ValueError("MiniMax H3 reference videos need at least 5 frames (~0.2s at 24 fps)")
            while count % 17 != 5:
                count -= 1
            frames = frames[:count]
            if soundtrack is not None:
                ref_items.append({"type": "audio"})
            sample = list(range(0, frames.shape[0], PREVIS_FPS // QWEN_FPS))
            ref_items.append({"type": "video", "data": frames[sample],
                              "timestamps": [i / float(QWEN_FPS) for i in range(len(sample))]})
            latent = vae.encode(frames)
            audio_latent, ref_audio_t = (None, 0)
            if soundtrack is not None and audio_vae is not None:
                audio_latent, ref_audio_t = h3._encode_ref_audio(audio_vae, soundtrack)
            ref_blocks.append({"kind": "video_audio" if ref_audio_t else "video",
                               "latent_t": latent.shape[2], "latent_h": canvas_h // 16, "latent_w": canvas_w // 16,
                               "ref_audio_t": ref_audio_t, "latent": latent, "audio_latent": audio_latent})

        for audio in (ref_audios or {}).values():
            if audio is None:
                continue
            ref_items.append({"type": "audio"})
            if audio_vae is not None:
                audio_latent, ref_audio_t = h3._encode_ref_audio(audio_vae, audio)
                ref_blocks.append({"kind": "audio", "ref_audio_t": ref_audio_t, "audio_latent": audio_latent})

        if control_block is None:
            raise ValueError("{} the control previs was not packed.".format(HEADER))
        control_index = next(index for index, block in enumerate(ref_blocks) if block is control_block)

        tokens = clip.tokenize(prompt, minimax_ref_items=ref_items)
        cond = clip.encode_from_tokens_scheduled(tokens)
        if ref_blocks:
            cond = node_helpers.conditioning_set_values(cond, {"minimax_refs": ref_blocks})

        text_len = int(cond[0][0].shape[1])
        verification = verify_aligned_packing(ref_blocks, control_index, text_len, target_video, target_audio)
        verification["target_latent"] = tuple(int(v) for v in target_video.shape)
        logging.info(console_report(
            previs_video_index, source_frames, frame_count, max(0, frame_count - source_frames),
            (source_width, source_height), (width, height), verification, len(ref_blocks), note))
        return io.NodeOutput(cond, geometry["latent"])
