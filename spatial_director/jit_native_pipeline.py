"""Local JiT generation using the caller's ComfyUI model and encoders."""
import math
import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management as model_management
from comfy.utils import ProgressBar

from .jit03_bridge import TIME_BACKEND, Picture, attach, make_scene_model
from .jit03_bridge.camera_history import select_blocks
from .jit03_bridge.native import patchify_video, _patchify_image
from .jit03_bridge.scene_history import full_block_reference
from .jit_h3_grounding import box_conditions
from .jit_h3_weights import register
from .jit_native_attention import bridge_kernel, bridge_streaming_kernel
from . import jit_native_cache as cache
from .jit_native_recording import prepare_recording
from .jit_native_sampling import rollout_with_retry


def _fit(image, transform):
    height, width = image.shape[:2]
    tw, th = transform['target_width'], transform['target_height']
    if (width, height) == (tw, th):
        return image[..., :3].float().cpu()
    sw, sh = transform['source_width'], transform['source_height']
    if abs(width / height - sw / sh) > .005:
        raise ValueError('First-frame aspect ratio differs from the shot raster')
    out_w, out_h = round(sw * transform['scale']), round(sh * transform['scale'])
    pixels = F.interpolate(image[None, ..., :3].movedim(-1, 1).float(),
                           size=(out_h, out_w), mode='bilinear', align_corners=False)[0].movedim(0, -1).cpu()
    result = torch.zeros((th, tw, 3), dtype=pixels.dtype)
    x, y = round(transform['offset_x']), round(transform['offset_y'])
    result[y:y + out_h, x:x + out_w] = pixels
    return result


def fit_av(video, source_size, width, height):
    """Remove JiT letterboxing and fit the original frame to the AV canvas."""
    if width % 32 or height % 32 or min(width, height) < 32:
        raise ValueError('H3 AV width and height must be divisible by 32')
    if (width, height) == (832, 480):
        return video
    sw, sh = source_size
    original_scale = min(832 / sw, 480 / sh)
    iw, ih = round(sw * original_scale), round(sh * original_scale)
    x, y = round((832 - iw) / 2), round((480 - ih) / 2)
    crop = video[:, y:y + ih, x:x + iw].movedim(-1, 1)
    scale = min(width / sw, height / sh)
    ow, oh = round(sw * scale), round(sh * scale)
    resized = F.interpolate(crop, size=(oh, ow), mode='bilinear', align_corners=False).movedim(1, -1)
    result = torch.zeros((len(video), height, width, 3), dtype=video.dtype, device=video.device)
    x, y = round((width - ow) / 2), round((height - oh) / 2)
    result[:, y:y + oh, x:x + ow] = resized
    return result


def _encode_text(clip, text, items=None):
    tokens = clip.tokenize(text, minimax_ref_items=items)
    result = clip.encode_from_tokens(tokens, return_dict=True)
    hidden = result['cond'][0].detach().cpu()
    tags = result['minimax_token_tags'].detach().cpu()
    if (hidden.ndim != 2 or hidden.shape[1] != 5120 or len(hidden) != len(tags)
            or not torch.isfinite(hidden).all() or ((tags < 0) | (tags > 1)).any()):
        raise ValueError('Expected raw MiniMax Qwen hidden states and modality tags')
    if items and not (tags == 0).any():
        raise ValueError('MiniMax Qwen did not encode the video reference')
    return hidden, tags


def _encode_sampled(vae, pixels):
    module = vae.first_stage_model
    if (module.clip_length, module.token_drop) != (17, 3) or len(pixels) not in (1, 17):
        raise ValueError('Expected MiniMax video VAE and one or seventeen frames')
    if not torch.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 1:
        raise ValueError('JiT video reference pixels must be finite RGB values in [0,1]')
    model_management.load_models_gpu([vae.patcher], memory_required=6 * 1024**3,
                                     force_full_load=vae.disable_offload)
    x = pixels.detach().cpu().float().mul(2).sub(1).permute(3, 0, 1, 2).unsqueeze(0).to(vae.vae_dtype)
    opening = len(pixels) == 1
    x = x.expand(-1, -1, 124, -1, -1) if opening else torch.cat([x, x[:, :, -1:].expand(-1, -1, 5, -1, -1)], dim=2)
    moments = module.encode_temporal(x, vae.device)
    if tuple(moments.shape) != (1, 48, 37 if opening else 7, 30, 52):
        raise ValueError('Unexpected MiniMax video VAE moments')
    mean, logvar = moments.float().cpu().chunk(2, dim=1)
    noise = torch.randn(mean.shape, generator=torch.Generator(device='cpu').manual_seed(42), dtype=torch.float32)
    sampled = (mean + (.5 * logvar.clamp(-30., 20.)).exp() * noise).half().float()
    offset = module.latents_mean.detach().cpu().float().reshape(1, -1, 1, 1, 1)
    scale = module.latents_std.detach().cpu().float().reshape(1, -1, 1, 1, 1)
    return ((sampled - offset) / scale).bfloat16().float()[:, :, :1 if opening else 5].clone()


def _camera(rows):
    poses = []
    for row in rows:
        c = row['camera']
        yaw, pitch = np.deg2rad([c['yaw'], c['pitch']])
        forward = np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), np.sin(pitch)])
        right = np.cross(forward, [0., 0., 1.])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack([right, -up, forward])
        pose[:3, 3] = c['position']
        poses.append(pose)
    return {'c2w': np.asarray(poses)}


def _picture_inputs(pictures, records, doc, *, enforce_unique):
    supplied = {}
    for key, image in (pictures or {}).items():
        if not isinstance(key, str) or not key.startswith('picture_') or not key[8:].isdigit():
            raise ValueError('Picture inputs must use their numbered slots')
        number = int(key[8:])
        if number not in range(1, 10) or number in supplied:
            raise ValueError('Invalid or duplicate Picture number')
        if image is not None:
            supplied[number] = image
    tracks = {t['track_id']: t for t in doc['tracks']}
    bindings = {}
    for record in records:
        for obj in record['objects']:
            number = obj['picture_index']
            if number is None:
                continue
            old = bindings.get(number)
            if old is not None and old != obj['track_id'] and enforce_unique and number in supplied:
                raise ValueError(f'Picture {number} is bound to multiple visible tracks')
            bindings[number] = obj['track_id']
    return supplied, bindings, tracks


def _encode_picture(vae, image, number):
    if (not torch.is_tensor(image) or image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] < 3
            or not image.is_floating_point() or not torch.isfinite(image).all()
            or image.min() < 0 or image.max() > 1):
        raise ValueError(f'Picture {number} must be one finite RGB image in [0,1]')
    h, w = image.shape[1:3]
    scale = min(384 / w, 384 / h)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    pixels = F.interpolate(image[..., :3].movedim(-1, 1).float(), size=(height, width),
                           mode='bilinear', align_corners=False).movedim(1, -1).cpu()
    canvas = torch.full((1, 384, 384, 3), 127 / 255, dtype=torch.float32)
    x, y = (384 - width) // 2, (384 - height) // 2
    canvas[:, y:y + height, x:x + width] = pixels
    latent = vae.encode(canvas)
    if latent.shape != (1, 24, 1, 24, 24) or not torch.isfinite(latent).all():
        raise ValueError(f'Picture {number} could not be encoded by the MiniMax video VAE')
    return latent[0, :, 0].detach().cpu().contiguous()


def generate(packet, model, clip, vae, audio_vae, first_frames, prompt, descriptions=None, seed=42, shot_prompts=None, pictures=None):
    """Produce authored RGB and H3-aligned RGB, one independent history per shot."""
    if model.patches or model.injections:
        raise ValueError('JiT requires an unpatched Stage 1 model; connect it to jit_base_model')
    options = model.model_options
    transformer = options.get('transformer_options', {})
    if options.get('model_function_wrapper') or transformer.get('patches') or transformer.get('patches_replace'):
        raise ValueError('JiT requires a Stage 1 model without execution wrappers; connect it to jit_base_model')
    doc = packet.unpack()
    shot_count = doc['frames'][-1]['shot_index'] + 1
    if first_frames is not None and (first_frames.ndim != 4 or len(first_frames) != shot_count):
        raise ValueError('Connect one real first frame for each shot, in shot order')
    if clip is None or vae is None or audio_vae is None:
        raise ValueError('Connect local MiniMax CLIP, video VAE and audio VAE')
    shot_prompts = shot_prompts or {}
    if not isinstance(shot_prompts, dict) or any(not isinstance(k, str) or not isinstance(v, str) or not v.strip()
                                                for k, v in shot_prompts.items()):
        raise ValueError('Shot prompts must map shot indices to nonempty text')
    if set(shot_prompts) - {str(i) for i in range(shot_count)}:
        raise ValueError('Shot prompts contain an unknown shot index')
    records = [prepare_recording(packet, i, shot_prompts.get(str(i), prompt), descriptions) for i in range(shot_count)]
    supplied, bindings, tracks = _picture_inputs(pictures, records, doc, enforce_unique=first_frames is None)
    trial = 'stock' if first_frames is not None else 'pictures' if supplied else 'boxes_only'
    chosen = sorted(set(supplied) & set(bindings)) if trial == 'pictures' else []
    if trial == 'pictures' and not chosen:
        raise ValueError('No connected Picture matches a visible track binding')
    progress = ProgressBar(2 * shot_count + 3 * sum(r['blocks'] for r in records) + 1 + len(chosen))
    bank = []
    for number in chosen:
        track = bindings[number]
        kind = tracks[track]['kind'].lower()
        family = 'actor' if kind in ('character', 'actor', 'person') else 'wall' if kind == 'wall' else 'prop'
        bank.append(Picture(number, track, _encode_picture(vae, supplied[number], number), family))
        progress.update(1)
    prepared = []
    # Finish all VAE work before loading the transformer.
    for index, record in enumerate(records):
        first_z = None
        if first_frames is not None:
            first = _fit(first_frames[index], record['transform'])
            first_z = _encode_sampled(vae, first.unsqueeze(0))
        progress.update(1)
        ids = [obj['track_id'] for obj in record['objects']]
        blocks = []
        for b in range(record['blocks']):
            rows = record['frames'][b * 17:(b + 1) * 17]
            images, mask = box_conditions({'frames': rows}, ids, color_seed=42)
            video = torch.from_numpy(np.stack([np.asarray(image) for image in images]).copy()).float().div_(255)
            encoded = _encode_sampled(vae, video)
            blocks.append(dict(boxes=patchify_video(encoded).cpu(), mask=mask, video=video))
            progress.update(1)
        prepared.append(dict(record=record, first=first_z, blocks=blocks))
    sr = audio_vae.audio_sample_rate
    if sr != 32000:
        raise ValueError('Expected MiniMax audio VAE at 32 kHz')
    silence = torch.zeros((1, 800 * round(124 / 24 * 40), 2))
    audio = audio_vae.encode(silence)
    if audio.shape != (1, 32, 2, 207):
        raise ValueError('Expected stereo MiniMax audio VAE latents')
    audio = audio[0].permute(1, 2, 0).reshape(-1, 32).contiguous().cpu()
    progress.update(1)
    labels = {}
    for shot in prepared:
        record = shot['record']
        for obj in record['objects']:
            if obj['description'] not in labels:
                labels[obj['description']] = _encode_text(clip, obj['description'])
        if sum(len(labels[obj['description']][0]) for obj in record['objects']) > 512:
            raise ValueError('JiT label token budget exceeded; shorten track descriptions while preserving IDs')
        for index, block in enumerate(shot['blocks']):
            video = block.pop('video')
            global_text = _encode_text(clip, record['prompt'], [dict(type='video', data=video[[0, 12]], timestamps=[0., .5])])
            parts = [global_text] + [labels[obj['description']] for obj in record['objects']]
            lengths = [len(part[0]) for part in parts]
            block['condition'] = dict(block_index=index, track_ids=[o['track_id'] for o in record['objects']],
                actor_track_ids=[o['track_id'] for o in record['objects']
                                 if tracks[o['track_id']]['kind'].lower() in ('character','actor','person')],
                prompt=torch.cat([part[0] for part in parts]), text_lengths=lengths,
                text_token_tags=torch.cat([part[1] for part in parts]),
                text_groups=torch.repeat_interleave(torch.arange(-1, len(parts)-1), torch.tensor(lengths)),
                object_spatial_mask=block.pop('mask'), box_h=30, box_w=52, box_t=5,
                boxes=block.pop('boxes'), audio=audio, audio_t=1.)
            progress.update(1)
    clone = register(model, 1.)
    device = clone.load_device
    if device.type != 'cuda':
        raise ValueError('JiT native generation requires a CUDA device')
    generated, history_log, cache_hits, cache_writes, oom_retries = [], [], 0, 0, 0
    rng = torch.Generator(device=device).manual_seed(seed)
    try:
        model_management.load_models_gpu([clone], memory_required=6 * 1024**3)
        clone.pre_run()
        scene = make_scene_model(clone.model.diffusion_model, bridge_kernel, device,
                                 transformer_options=clone.model_options.get('transformer_options'),
                                 trial=trial, pictures=bank)
        coverage_log = []
        for shot_index, shot in enumerate(prepared):
            record, blocks = shot['record'], shot['blocks']
            camera, previous = _camera(record['frames']), []
            shot_history = []
            first = shot['first'].to(device) if shot['first'] is not None else None
            shot_coverage = []
            key = cache.cache_key(model, [record, trial, supplied, [[p.number,p.track,p.kind,p.z] for p in bank],
                                          first_frames[shot_index] if first_frames is not None else None, shot['first'],
                                          [b['condition'] for b in blocks], rng.get_state()])
            for index, block in enumerate(blocks):
                _, gates = attach([block['condition']], bank, 'cpu', _patchify_image)
                shot_coverage.append({str(p.number): int(gates[-3-p.number][1].sum()) if -3-p.number in gates else 0
                                      for p in bank})
                selected, _ = select_blocks(camera, index)
                shot_history.append(selected)
                before = rng.get_state().cpu()
                saved = cache.read(key, index, before, selected)
                if saved is not None:
                    clean, state = saved
                    rng.set_state(state)
                    previous.append(clean)
                    cache_hits += 1
                    progress.update(1)
                    continue
                refs = [full_block_reference(previous[n][0], n, slot) for slot, n in enumerate(selected)]
                history = {'reference_kind': 'static_scene_blocks', 'blocks': refs} if refs else None
                recent = previous[-1] if previous else None
                clean_history = recent if recent is not None else torch.empty((1,24,0,30,52),device=device)
                conditions = [blocks[index - 1]['condition']] if recent is not None else []
                def velocity(z, t, endpoint):
                    return scene(z, t, block['condition'], clean_history, conditions, first, None,
                                 r=endpoint, scene_history=history)
                fallback_scene = None
                def fallback(z, t, endpoint):
                    nonlocal fallback_scene
                    if fallback_scene is None:
                        fallback_scene = make_scene_model(clone.model.diffusion_model, bridge_streaming_kernel, device,
                            transformer_options=clone.model_options.get('transformer_options'),trial=trial,pictures=bank)
                    return fallback_scene(z, t, block['condition'], clean_history, conditions, first, None,
                                          r=endpoint, scene_history=history)
                result, retried = rollout_with_retry(velocity, fallback, (1, 24, 5, 30, 52), device, rng,
                                                     model_management.soft_empty_cache)
                clean, _, _ = result
                oom_retries += int(retried)
                clean = clean.cpu()
                if cache.write(key, index, before, selected, clean, rng.get_state()):
                    cache_writes += 1
                previous.append(clean)
                progress.update(1)
            generated.append(torch.cat(previous, dim=2))
            history_log.append(shot_history)
            coverage_log.append(shot_coverage)
    finally:
        clone.eject_model()
        clone.cleanup()
    shots = []
    for shot, latents in zip(prepared, generated):
        decoded = vae.decode(latents)
        if decoded.ndim == 5 and decoded.shape[0] == 1:
            decoded = decoded[0]
        if len(decoded) != shot['record']['video']:
            raise ValueError('Video VAE returned an unexpected frame count')
        if not all(torch.isfinite(part).all() for part in decoded.split(17)):
            raise ValueError('Video VAE returned nonfinite pixels')
        shots.append(decoded[:shot['record']['authored']].cpu())
        progress.update(1)
    authored = torch.cat(shots)
    n = len(authored)
    padded = max(5, n) + (5 - max(5, n)) % 17
    av_video = torch.cat((authored, authored[-1:].expand(padded - n, -1, -1, -1)))
    return authored, av_video, dict(backend=TIME_BACKEND, frames=n, h3_frames=padded,
                                    shots=shot_count, history=history_log, video_vae='sampled_local_fp16',
                                    cache_hits=cache_hits, cache_writes=cache_writes, oom_retries=oom_retries,
                                    reference_mode=trial, picture_coverage=coverage_log,
                                    missing_picture_numbers=sorted(set(bindings)-set(supplied)) if trial!='stock' else [],
                                    unused_picture_numbers=sorted(set(supplied)-set(chosen)),
                                    picture_mask='conservative_bbox' if trial=='pictures' else None)
