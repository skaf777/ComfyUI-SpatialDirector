"""Attach the selected artistic images to MiniMax H3 as native keyframe guides.

The only conditioning mechanism used here is the stock ``MiniMaxH3AddGuide.execute()``. It
already validates the AV latent, measures the real frame count, resizes the image, VAE-encodes
it and appends ``{"resolved_frame_index": ..., "latent": ...}`` to ``minimax_keyframes``. This
module decides *which* frame and *which* image, then calls that function unchanged.

``minimax_refs`` (ordinary <Picture n>/<Video n> references), the text embeddings, the audio
conditioning and the AV latent are never rebuilt here; only the conditioning metadata of the
positive entry is replaced by the native helper, exactly as the stock guide node does.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from .contracts import STATUS_APPLIED, STATUS_CONFLICT, STATUS_REJECTED

ADAPTER_HEADER = "SPATIALDIRECTOR KEYFRAME H3 ADAPTER"


class GuideError(ValueError):
    """A guide cannot be attached to this H3 conditioning."""


# --- the H3 frame grid -----------------------------------------------------------------------------------------------

def _frame_per_token():
    from comfy.ldm.minimax.model import FRAME_PER_TOKEN  # noqa: PLC0415 - needs ComfyUI/torch

    return FRAME_PER_TOKEN


def video_latent(latent):
    """The video tensor of a MiniMax H3 AV latent, or ``GuideError``."""
    samples = (latent or {}).get("samples")
    if samples is None or not getattr(samples, "is_nested", False):
        raise GuideError("Cinematic Keyframes needs the MiniMax H3 AV latent (video + audio).")
    tensors = samples.unbind()
    if len(tensors) != 2 or tensors[0].ndim != 5 or tensors[0].shape[1] != 24:
        raise GuideError("Cinematic Keyframes needs a [B, 24, T, H, W] MiniMax H3 video latent.")
    return tensors[0]


def latent_frame_count(video) -> int:
    """Pixel frames the latent represents, on the model's own 17n+5 grid."""
    table = _frame_per_token()
    return int(sum(table[index % 5] for index in range(int(video.shape[2]))))


def latent_size(latent) -> dict:
    video = video_latent(latent)
    return {"frames": latent_frame_count(video),
            "height": int(video.shape[3]) * 16,
            "width": int(video.shape[4]) * 16,
            "latent_t": int(video.shape[2])}


def guide_frames(keyframe: dict) -> int:
    """Pixel frames an existing keyframe latent covers; 1 for a still image guide."""
    latent = keyframe.get("latent")
    if latent is None or int(getattr(latent, "ndim", 0)) < 3:
        return 1
    latent_t = int(latent.shape[2])
    if latent_t <= 1:
        return 1
    table = _frame_per_token()
    frames = int(sum(table[index % 5] for index in range(latent_t)))
    return max(1, frames)


def existing_guides(positive) -> list:
    """Every keyframe already on the conditioning, including the Structure Control guide."""
    guides = []
    for entry in positive or ():
        if not isinstance(entry, (list, tuple)) or len(entry) < 2:
            continue
        metadata = entry[1] if isinstance(entry[1], dict) else {}
        for keyframe in metadata.get("minimax_keyframes") or ():
            if not isinstance(keyframe, dict):
                continue
            index = keyframe.get("resolved_frame_index")
            if not isinstance(index, int) or isinstance(index, bool):
                continue
            guides.append({"resolved_frame_index": index, "frames": guide_frames(keyframe)})
    return guides


def guide_conflict(index: int, guides) -> tuple:
    """(conflict, note) of a still guide at ``index`` against the guides already attached."""
    for guide in guides:
        start = int(guide["resolved_frame_index"])
        frames = max(1, int(guide["frames"]))
        if frames == 1 and start == index:
            return (f"another single-frame guide is already anchored at frame {index}", "")
        if frames > 1 and start == index:
            return (f"an existing {frames}-frame guide starts at frame {index}", "")
    for guide in guides:
        start = int(guide["resolved_frame_index"])
        frames = max(1, int(guide["frames"]))
        if frames > 1 and start < index < start + frames:
            return ("", f"frame {index} lies inside the existing {frames}-frame guide at {start}; "
                        f"the conditioning is additive, no guide was removed")
    return ("", "")


# --- image loading ---------------------------------------------------------------------------------------------------

def load_image(path: Path, expected_sha256: str = ""):
    """The card image as a ComfyUI IMAGE tensor ``[1, H, W, 3]`` in 0..1."""
    path = Path(path)
    if not path.is_file():
        raise GuideError(f"the card image {path.name} is missing from the library")
    data = path.read_bytes()
    if expected_sha256 and hashlib.sha256(data).hexdigest() != expected_sha256:
        raise GuideError(f"the card image {path.name} no longer matches its recorded sha256")
    try:
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415
        from PIL import Image, ImageOps  # noqa: PLC0415
    except Exception as error:  # pragma: no cover - ComfyUI always ships these
        raise GuideError(f"image decoding needs Pillow, numpy and torch: {error}") from error
    try:
        image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    except Exception as error:
        raise GuideError(f"the card image {path.name} is not a readable image: {error}") from error
    array = np.asarray(image, dtype="float32") / 255.0
    return torch.from_numpy(array)[None]


# --- native attachment -----------------------------------------------------------------------------------------------

def extract_native_output(result):
    """The conditioning returned by ``io.NodeOutput`` in the installed ComfyUI version."""
    args = getattr(result, "args", None)
    if args is not None:
        if not args:
            raise GuideError("MiniMaxH3AddGuide returned no conditioning")
        return args[0]
    if isinstance(result, tuple) and len(result) == 1:
        return result[0]
    if isinstance(result, list) and result and isinstance(result[0], (list, tuple)):
        if len(result) == 1 and len(result[0]) == 2 and isinstance(result[0][1], dict):
            # A bare conditioning list is not a NodeOutput; keep it as the conditioning.
            return result
        return result[0]
    return result


def add_guide(positive, latent, frame_index: int, vae, image):
    """Call the stock MiniMax H3 guide node once."""
    frames = latent_frame_count(video_latent(latent))
    if frame_index < 0 or frame_index >= frames:
        raise GuideError(f"frame {frame_index} is outside the {frames} frames of the H3 latent")
    if vae is None:
        raise GuideError("Cinematic Keyframes needs the MiniMax H3 video VAE to encode a guide")
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3AddGuide  # noqa: PLC0415

    result = MiniMaxH3AddGuide.execute(positive=positive, latent=latent, frame_idx=frame_index,
                                       vae=vae, image=image)
    return extract_native_output(result)


def conditioning_signature(positive) -> dict:
    """Identity of everything the guides must not touch."""
    entries = []
    for entry in positive or ():
        if not isinstance(entry, (list, tuple)) or len(entry) < 2:
            continue
        metadata = entry[1] if isinstance(entry[1], dict) else {}
        keys = tuple(sorted(
            (key, id(value)) for key, value in metadata.items() if key != "minimax_keyframes"))
        entries.append((id(entry[0]), keys))
    return {"entries": entries,
            "references": [id((entry[1] or {}).get("minimax_refs"))
                           for entry in positive or () if isinstance(entry, (list, tuple))
                           and len(entry) > 1 and isinstance(entry[1], dict)]}


def preservation(positive, before: dict) -> dict:
    """Readable state of the untouched parts of the conditioning."""
    after = conditioning_signature(positive)
    references = "preserved" if before.get("references") == after.get("references") else "CHANGED"
    others = "preserved" if before.get("entries") == after.get("entries") else "CHANGED"
    return {"references": references,
            "audio": "preserved" if others == "preserved" else "CHANGED",
            "latent": "preserved"}


def attach_guides(positive, latent, vae, plans, *, loader=load_image, library_name: str = "") -> tuple:
    """Attach every applicable plan in time order. Returns (conditioning, applied, notes)."""
    from .library import image_path  # noqa: PLC0415 - avoids a cycle at import time

    ordered = sorted((plan for plan in plans if plan.applies),
                     key=lambda plan: (plan.frame_index, plan.code))
    guides = existing_guides(positive)
    applied, notes = [], []
    for plan in ordered:
        conflict, note = guide_conflict(int(plan.frame_index), guides)
        if conflict:
            plan.status = STATUS_CONFLICT
            plan.reason = conflict
            notes.append(f"{plan.code} at frame {plan.frame_index}: {conflict}")
            continue
        try:
            path = image_path(library_name, plan.card)
            image = loader(path, plan.sha256)
            positive = add_guide(positive, latent, int(plan.frame_index), vae, image)
        except Exception as error:
            plan.status = STATUS_REJECTED
            plan.reason = str(error)
            notes.append(f"{plan.code} at frame {plan.frame_index} was rejected: {error}")
            continue
        guides.append({"resolved_frame_index": int(plan.frame_index), "frames": 1})
        plan.status = STATUS_APPLIED
        applied.append(plan)
        if note:
            notes.append(f"{plan.code} at frame {plan.frame_index}: {note}")
    return positive, applied, notes
