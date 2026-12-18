"""Thin adapter from SpatialDirector wall masks to BFS native H3 Picture binding.

The adapter performs no attention math of its own: it validates the immutable mask
packet and the native H3 ``positive``/``latent`` pair, then calls the installed
``BFSMiniMaxH3ReferenceBinding.apply`` once per visible wall Picture. The original
conditioning and latent are read-only and never modified or copied.
"""

from __future__ import annotations

import importlib
import math

import numpy as np

from .spatial_masks import SpatialMaskPacket, validate_packet

BFS_NODE_ID = "BFSMiniMaxH3ReferenceBinding"
BFS_BINDING_OPTION = "bfs_h3_reference_binding"
BFS_TARA_MARKER = "bfs_h3_native_temporal_v1"


def _finite_number(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(float(value)))


def validate_native_inputs(packet, positive, latent):
    """Check the native H3 conditioning layout and the target latent against the packet."""
    from .cinematic_keyframes.h3_adapter import latent_size

    size = latent_size(latent)
    if size["frames"] != packet.aligned_count:
        raise ValueError(
            f"Spatial masks: need {size['frames']} frames, got {packet.aligned_count}"
        )
    if size["width"] <= 0 or size["height"] <= 0 or size["latent_t"] <= 0:
        raise ValueError("Spatial masks: the target H3 latent has an invalid size")
    if not isinstance(positive, (list, tuple)) or not positive:
        raise ValueError("Connect positive from the same H3 Reference to Video AutoCache.")
    signatures = []
    for entry in positive:
        if not isinstance(entry, (list, tuple)) or len(entry) < 2 or not isinstance(entry[1], dict):
            raise ValueError("Invalid native H3 conditioning entry")
        meta = entry[1]
        refs = meta.get("minimax_refs")
        if not isinstance(refs, (list, tuple)) or not refs:
            raise ValueError("Native H3 minimax_refs missing")
        keyframes = meta.get("minimax_keyframes")
        if keyframes:
            raise ValueError("Disable Cinematic Keyframes for this isolated wall-binding test")
        ref_kinds = []
        for ref in refs:
            if not isinstance(ref, dict):
                raise ValueError("Invalid native H3 reference metadata")
            kind = ref.get("kind")
            if kind not in ("image", "video", "video_audio", "audio"):
                raise ValueError(f"Unknown native H3 reference kind: {kind!r}")
            ref_kinds.append(kind)
        images = [ref for ref in refs if ref.get("kind") == "image"]
        videos = [ref for ref in refs if ref.get("kind") in ("video", "video_audio")]
        if not packet.min_picture_count <= len(images) <= 9:
            raise ValueError(
                "Native Picture count differs from scene bindings. Inspect AutoCache Cache Status. "
                f"Expected at least {packet.min_picture_count} native Pictures, found {len(images)}."
            )
        if any(not 1 <= picture <= len(images) for picture in packet.active_pictures):
            raise ValueError("Spatial masks refer to an unavailable native Picture")
        if not videos or videos[0].get("latent_t") != size["latent_t"]:
            raise ValueError("Video 1 must be an aligned video reference of matching duration")
        signatures.append(tuple(
            (ref.get("kind"), ref.get("latent_t"), ref.get("latent_h"),
             ref.get("latent_w"), ref.get("ref_audio_t"))
            for ref in refs
        ))
    if any(signature != signatures[0] for signature in signatures[1:]):
        raise ValueError("Inconsistent native ref layout across positive entries")
    return size


def _aspect_note(packet, size):
    source = packet.width / packet.height
    target = size["width"] / size["height"]
    difference = abs(source / target - 1.0)
    if difference < 1e-9:
        return ""
    return (f"full-frame resize assumed: previs {packet.width}x{packet.height} to target "
            f"{size['width']}x{size['height']} ({difference * 100:.1f}% aspect difference; "
            "no crop, pad or flip is inserted by this adapter)")


def apply_wall_bindings(model, packet, positive, latent, enabled=True, strength=1.25):
    """Apply masked native-Picture gains to ``model`` and return ``(result, report)``.

    OFF or strength 1.0 returns the exact incoming model without validating the
    packet, looking up BFS or cloning anything. Local clones only; incoming model
    and its ``model_options`` are never modified.
    """
    if not enabled or strength == 1.0:
        return model, "DISABLED / neutral: original MODEL"
    if not _finite_number(strength) or not 1.0 <= float(strength) <= 4.0:
        raise ValueError("strength must be finite and in [1,4]")
    strength = float(strength)
    validate_packet(packet)
    if not packet.active_pictures:
        report = ["NO VISIBLE EXPLICIT WALL BINDINGS"]
        report.extend(f"Note: {note}" for note in packet.diagnostics)
        return model, "\n".join(report)
    size = validate_native_inputs(packet, positive, latent)

    options = getattr(model, "model_options", None)
    if not isinstance(options, dict) or not options.get(BFS_TARA_MARKER):
        raise ValueError("Connect SpatialDirector H3 Spatial Binding AFTER BFS MiniMax H3 TARA")
    transformer_options = options.get("transformer_options", {})
    if isinstance(transformer_options, dict) and transformer_options.get(BFS_BINDING_OPTION):
        raise ValueError("Pilot expects no other BFS reference binding; avoid stacking duplicate gains")

    try:
        registry = importlib.import_module("nodes").NODE_CLASS_MAPPINGS
    except Exception as error:
        raise ValueError(
            "BFS H3 Reference Attention Binding unavailable; check installed BFSNodes."
        ) from error
    binder_class = registry.get(BFS_NODE_ID) if isinstance(registry, dict) else None
    if binder_class is None or not callable(getattr(binder_class, "apply", None)):
        raise ValueError("BFS H3 Reference Attention Binding unavailable; check installed BFSNodes.")
    binder = binder_class()

    result = model
    report = [
        f"Wall mask batch {packet.aligned_count}x{packet.height}x{packet.width}; "
        f"H3 {size['frames']} frames; gain {strength:g}; others 1",
        "Preflight: native Picture count, reference order metadata and Video 1 latent_t match; "
        "Picture photo identity and Video 1 content are not verified by the graph - "
        "inspect AutoCache Cache Status.",
        "V1 full-frame assumption: no crop, pad or flip between the previs and the "
        "generation; BFS area-downsamples the full-viewport mask to the target token grid.",
    ]
    note = _aspect_note(packet, size)
    if note:
        report.append(note)
    walls_by_picture = {}
    for binding in packet.bindings:
        walls_by_picture.setdefault(binding.picture_index, []).append(binding)

    for picture in sorted(packet.active_pictures):
        mask_bool = np.equal(packet.codes, picture)  # new writable array
        if not mask_bool.any():
            continue
        frame_coverage = mask_bool.reshape(mask_bool.shape[0], -1).mean(axis=1)
        nonzero_frames = int((frame_coverage > 0).sum())
        coverage_min = float(frame_coverage.min()) * 100.0
        coverage_mean = float(frame_coverage.mean()) * 100.0
        # Collapse to 1 only when all frames are identical across the WHOLE take.
        # Never collapse merely because the camera is static within a shot.
        if all(np.array_equal(one, mask_bool[0]) for one in mask_bool[1:]):
            mask_bool = mask_bool[:1].copy()
        mask = torch_from_numpy_float(mask_bool)
        result, = binder.apply(
            model=result, enabled=True, picture_index=picture,
            reference_strength=strength, other_reference_strength=1.0,
            target_mask=mask,
        )
        walls = ", ".join(
            f"{item.entity_key} ({item.label})"
            for item in walls_by_picture.get(picture, ())
        ) or "none"
        report.append(
            f"Picture {picture}: {tuple(mask.shape)}; native logit gain {strength:g}; "
            f"nonzero_frames {nonzero_frames}/{packet.aligned_count}; "
            f"coverage min {coverage_min:.3f}% mean {coverage_mean:.3f}%; walls {walls}"
        )
        del mask, mask_bool  # BFS owns its CPU float32 clone, not our temporary
    for diagnostic in packet.diagnostics:
        report.append(f"Note: {diagnostic}")
    return result, "\n".join(report)


def torch_from_numpy_float(mask_bool):
    """Convert a writable boolean [M,H,W] mask to a contiguous float32 torch tensor."""
    import torch

    array = mask_bool if mask_bool.flags.c_contiguous else np.ascontiguousarray(mask_bool)
    return torch.from_numpy(array).to(dtype=torch.float32)
