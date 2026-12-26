"""Mundo presentation and sampled H3 VAE conditions, in one visual order."""

from pathlib import Path
import re
import torch

from comfy import model_management as mm
from comfy.ldm.minimax.model import patchify_video
from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
from comfy_extras.nodes_minimax_h3 import _resize
import node_helpers


def picture_plan(tracks, pictures):
    entries = []
    for key, image in pictures.items():
        if image is None:
            continue
        source = int(key.removeprefix("picture_"))
        bound = [t for t in tracks if t["picture_index"] == source and t["present"]]
        roles = {t["role"] for t in bound}
        if len(roles) > 1:
            raise ValueError(f"Picture {source} has conflicting environment and subject bindings")
        entries.append(
            dict(
                source=source,
                role=next(iter(roles), "context"),
                track_ids=[t["track_id"] for t in bound],
                image=image,
            )
        )
    entries.sort(key=lambda e: (e["role"] == "reference", e["source"]))
    for internal, entry in enumerate(entries, 1):
        entry["internal"] = internal
    return entries


def remap_prompt(prompt, plan):
    ids = {e["source"]: e["internal"] for e in plan}

    def replace(match):
        source = int(match[1])
        if source not in ids:
            raise ValueError(f"Prompt uses unconnected Picture {source}")
        return f"<Picture {ids[source]}>"

    return re.sub(r"<Picture\s+(\d+)>", replace, prompt, flags=re.I)


def photo(image, role):
    h, w = image.shape[1:3]
    if role == "context":
        return _resize(image[:1], 640, 480, "center")
    scale = min(640 / w, 480 / h)
    w, h = max(1, round(w * scale)), max(1, round(h * scale))
    sized = _resize(image[:1], w, h, "disabled")
    canvas = sized.new_ones((1, 480, 640, 3))
    x, y = (640 - w) // 2, (480 - h) // 2
    canvas[:, y : y + h, x : x + w] = sized
    return canvas


def sample_moments(moments, channel_mean, channel_std):
    mean, logvar = moments.float().chunk(2, dim=1)
    noise = torch.randn(mean.shape, generator=torch.Generator("cpu").manual_seed(42), dtype=torch.float32)
    z = (mean + (0.5 * logvar.clamp(-30, 20)).exp() * noise.to(mean.device)).half().float()
    return (z - channel_mean.reshape(1, -1, 1, 1, 1).to(z)) / channel_std.reshape(1, -1, 1, 1, 1).to(z)


def posterior(vae, frames):
    core = vae.first_stage_model
    if not isinstance(core, MiniMaxH3VideoVAE):
        raise ValueError("Connect the H3 video VAE")
    pixels = frames.permute(3, 0, 1, 2).unsqueeze(0)
    with mm.cuda_device_context(vae.device):
        mm.load_models_gpu(
            [vae.patcher],
            memory_required=vae.memory_used_encode(pixels.shape, vae.vae_dtype),
            force_full_load=vae.disable_offload,
        )
        x = vae.process_input(pixels).to(vae.vae_dtype)
        if x.shape[2] == 1:
            moments = core._adaptive_encode(core._normalize_pixels(x.to(vae.device)))[:, :, -1:]
        else:
            moments = core.encode_temporal(x, vae.device)
        return sample_moments(moments, core.latents_mean, core.latents_std).to(vae.output_device)


def condition_rows(payload, device):
    # Mundo draws noise in latent order before patchification. Comfy's default draws in row order.
    result = []
    for z in payload["cond_video_latents"]:
        gen = torch.Generator("cpu").manual_seed(payload["seed"])
        noise = torch.randn(z.shape, generator=gen, dtype=torch.float32)
        result.append(patchify_video(0.999 * z + 0.001 * noise.to(z)).to(device))
    return torch.cat(result)


def encode(clip, vae, previs, data, prompt, pictures, encode_reference=None, *, frame_count=124):
    if (previs.ndim != 4 or not len(previs) or tuple(previs.shape[1:]) != (480, 640, 3)
            or tuple(data["ids"].shape) != tuple(previs.shape[:3])):
        raise ValueError("Connect the Mundo Previs frames and their matching MUNDO_DATA")
    plan = picture_plan(data["tracks"], pictures)
    prompt = remap_prompt(prompt, plan)
    previs = previs[:frame_count]
    items = [dict(type="video", data=previs[::12], timestamps=[i / 24 for i in range(0, len(previs), 12)])]
    sources = [("proxy", "Video 1", previs)]
    for e in plan:
        frame = photo(e["image"], e["role"])
        items.append(dict(type="image", data=frame))
        sources.append((e["role"], f"Picture {e['source']}", frame))
    system = Path(__file__).with_name("system_prompt.txt").read_text(encoding="utf-8")
    if frame_count != 124 or len(previs) != 124:
        timeline = (f"The reference contains {len(previs)} frames and the target contains {frame_count} "
                    "frames at 24 fps. Follow the proxy during its recorded interval.")
        system = system.replace("Reference and target both contain 124 frames at 24 fps.", timeline)
    cuts = [str(i) for i in data.get("cut_frames", ()) if 0 < i < len(previs)]
    if cuts:
        system = system.replace("Maintain one continuous shot without cuts, transitions, viewpoint resets or visible proxy geometry.",
                                "Follow the reference camera cuts at zero-based frame indices "
                                + ", ".join(cuts) + ". Preserve the shot order and keep proxy geometry invisible.")
    prefix = clip.tokenize(f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n")
    user = clip.tokenize(prompt + "<|im_end|>\n", minimax_ref_items=items)
    tokens = {key: [prefix[key][0] + user[key][0]] for key in user}
    cond = clip.encode_from_tokens_scheduled(tokens)
    refs = []
    for role, label, frames in sources:
        z = (posterior(vae, frames) if encode_reference is None
             else encode_reference("video" if role == "proxy" else "image", label, frames))
        t, h, w = z.shape[2:]
        refs.append(
            dict(
                kind="video" if role == "proxy" else "image",
                latent=z,
                latent_t=t,
                latent_h=h,
                latent_w=w,
                ref_audio_t=0,
                mundo_role=role,
            )
        )
    metadata = [{k: v for k, v in e.items() if k != "image"} for e in plan]
    cond = node_helpers.conditioning_set_values(
        cond, {"minimax_refs": refs, "minimax_visual_cond_noise_aug": 0.999, "mundo_pictures": metadata}
    )
    spans = [{k: v for k, v in ref.items() if k != "latent"} for ref in refs]
    return cond, spans
