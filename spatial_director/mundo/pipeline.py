"""Mundo H3 conditioning, model patches and matching sampler for AutoCache."""

import math
from comfy_extras.nodes_minimax_h3 import MiniMaxH3SigmaShift, _empty_av_latent
from . import conditioning, sampling, weights


def prepare(model, clip, vae, previs, data, prompt, pictures, lora, strength, encode_reference=None,
            *, width=640, height=480, length=124):
    if model is None or vae is None or previs is None or data is None:
        raise ValueError("MUNDO requires MODEL, video VAE, Mundo Previs on ref_video_0 and MUNDO_DATA.")
    if not math.isfinite(strength):
        raise ValueError("Mundo LoRA strength must be finite.")
    if strength and lora not in weights.files():
        raise FileNotFoundError(f"Select the Mundo LoRA in a registered loras directory: {lora}")
    if width < 32 or height < 32 or width % 32 or height % 32:
        raise ValueError("Mundo output width and height must be positive multiples of 32.")
    latent, frame_count = _empty_av_latent(width, height, length)
    cond, refs = conditioning.encode(clip, vae, previs, data, prompt, pictures, encode_reference,
                                     frame_count=frame_count)
    branch = weights.load(model, lora, refs, strength) if strength else model
    branch = MiniMaxH3SigmaShift.execute(branch, 12.0, 3.0).result[0]
    branch.add_object_patch("diffusion_model._cond_video_rows", conditioning.condition_rows)
    sampler, sigmas = sampling.sampler(latent)
    return branch, cond, latent, sampler, sigmas
