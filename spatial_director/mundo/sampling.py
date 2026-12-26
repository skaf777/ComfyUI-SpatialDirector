"""Mundo DPM-Solver++(2M) for ComfyUI's packed H3 video/audio carrier."""

import math
import torch
from comfy.samplers import KSAMPLER


def schedule(steps=32):
    base = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64)
    return 12 * base / (1 + 11 * base), 3 * base / (1 + 2 * base)


def advance(x, clean, sigmas, i, previous):
    s, end = sigmas[i : i + 2].to(x).unbind()
    ratio = end / s
    if i >= 2 and i + 2 < len(sigmas):
        prev = sigmas[i - 1].to(x)
        h = torch.logit(s) - torch.logit(end)
        h_prev = torch.logit(prev) - torch.logit(s)
        clean = clean + (h / (2 * h_prev)) * (clean - previous)
    return ratio * x + (1 - ratio) * clean


def sample(model, x, sigmas, extra_args=None, callback=None, disable=None, *, video_size, audio_size):
    vs, aus = schedule(len(sigmas) - 1)
    if not torch.allclose(sigmas, vs.to(sigmas)) or x.shape[-1] != video_size + audio_size:
        raise ValueError("Use the Mundo sigmas and its companion H3 AV latent")
    vs, aus = vs.to(x.device), aus.to(x.device)
    video, audio = x.split([video_size, audio_size], dim=-1)
    prev_v = prev_a = None
    scale = 12.0 / 3.0
    for i in range(len(sigmas) - 1):
        # The H3 carrier is (sigma_v/sigma_a)*audio; its denoised estimate is scale*x0_audio.
        packed = torch.cat((video, audio * (vs[i] / aus[i]).to(audio)), dim=-1)
        denoised = model(packed, sigmas[i].to(x).expand(x.shape[0]), **(extra_args or {}))
        if callback is not None:
            callback(dict(x=packed, i=i, sigma=sigmas[i], sigma_hat=sigmas[i], denoised=denoised))
        clean_v, carried_clean_a = denoised.split([video_size, audio_size], dim=-1)
        clean_a = carried_clean_a / scale
        video = advance(video, clean_v, vs, i, prev_v)
        audio = advance(audio, clean_a, aus, i, prev_a)
        prev_v, prev_a = clean_v, clean_a
    return torch.cat((video, audio * scale), dim=-1)


def sampler(latent):
    video, audio = latent["samples"].unbind()
    return KSAMPLER(
        sample, {"video_size": math.prod(video.shape[1:]), "audio_size": math.prod(audio.shape[1:])}
    ), schedule()[0].float()
