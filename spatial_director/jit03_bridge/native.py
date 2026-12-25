"""Selected and adapted from TencentARC/JiT-World at 5a357f2c10e3e13129458100b9a685539abf7608.
Changes: standalone dependencies, only needed classes/functions and methods,
no GPU loader, no sp, no CLI or patching. See included licenses.
"""
import math
import numpy as np
import torch
from torch import nn
_PATCH_T, _PATCH_H, _PATCH_W = 1, 2, 2
REFERENCE = 5


# renderer/runtime/code/diffsynth/models/minimax_h3_dit.py
def patchify_video(latent: torch.Tensor) -> torch.Tensor:
    # [1,24,T,H,W] -> [T*(H/2)*(W/2), 96]
    b, c, ft, fh, fw = (int(x) for x in latent.shape)
    t, h, w = ft // _PATCH_T, fh // _PATCH_H, fw // _PATCH_W
    packed = latent.reshape(b, c, t, _PATCH_T, h, _PATCH_H, w, _PATCH_W)
    packed = torch.einsum("nctrhpwq->nthwcrpq", packed)
    return packed.reshape(b * t * h * w, c * _PATCH_T * _PATCH_H * _PATCH_W).contiguous()

def unpatchify_video(rows: torch.Tensor, ft: int, fh: int, fw: int, channel: int = 24) -> torch.Tensor:
    # [T*(H/2)*(W/2), 96] -> [1,24,T,H,W]  (inverse of patchify_video; ft/fh/fw match its input)
    t, h, w = ft // _PATCH_T, fh // _PATCH_H, fw // _PATCH_W
    packed = rows.reshape(-1, t, h, w, channel, _PATCH_T, _PATCH_H, _PATCH_W)
    latent = torch.einsum("nthwcrpq->nctrhpwq", packed)
    return latent.reshape(-1, channel, ft, fh, fw).contiguous()

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)

def _apply_rope(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    rot_dim = freqs.shape[-1]
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    cos = torch.cos(freqs).to(x.dtype).unsqueeze(1)
    sin = torch.sin(freqs).to(x.dtype).unsqueeze(1)
    x_rot = (x_rot * cos) + (_rotate_half(x_rot) * sin)
    return torch.cat((x_rot, x_pass), dim=-1)

def _modulate_scale_shift(x, shift, scale, indices):
    # Cast back to x: index_select on the AdaLN params can promote the expression.
    return (x * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)).to(x.dtype)


# renderer/runtime/code/diffsynth/models/minimax_h3_dit_comfy.py
class MiniMaxH3ComfyPrunedTimeEmbedder(nn.Module):
    def __init__(self, table_getter):
        super().__init__()
        self._table_getter = table_getter

    def forward(self, t: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
        table = self._table_getter().to(device=t.device, dtype=torch.float32)
        pos = t.to(torch.float32).clamp(0.0, 1.0) * (table.shape[0] - 1)
        i0 = pos.floor().long().clamp(max=table.shape[0] - 2)
        weight = (pos - i0).unsqueeze(1)
        t_emb = torch.lerp(table[i0], table[i0 + 1], weight)
        return t_emb.to(dtype)


# renderer/source/block_conditions.py
def align_live_tracks(previous, current):
    history_ids, current_ids = previous['track_ids'], current['track_ids']
    if history_ids == current_ids:
        return previous, current
    all_ids = list(dict.fromkeys([*history_ids, *current_ids]))
    if len(all_ids) > 512:
        raise ValueError('Adjacent blocks exceed the model capacity of 512 object tracks')
    union = {track: index for index, track in enumerate(all_ids)}

    def remap(condition):
        groups = condition['text_groups'].clone()
        regions = condition['object_spatial_mask']
        columns = torch.tensor([union[track] for track in condition['track_ids']], dtype=torch.long)
        aligned = regions.new_zeros((len(regions), len(all_ids)))
        aligned[:, columns] = regions
        positive = groups >= 0
        groups[positive] = columns[groups[positive]]
        return dict(condition, text_groups=groups, object_spatial_mask=aligned)

    return remap(previous), remap(current)


# renderer/runtime/attention.py
def allows(qrole, qblock, krole, kblock):
    own = qblock == kblock
    return ((own & (qrole <= 1) & (krole <= qrole)) |
            ((qrole == 2) & ((own & (krole <= 1)) | ((krole == 2) & (kblock <= qblock)))) |
            ((qrole == 3) & ((own & (krole <= 1)) |
             ((krole == 2) & (kblock < qblock) & (kblock >= qblock-5)) |
             (own & (krole == 3)))))


# renderer/native_h3/stage1_attention.py
def memory_allows(qrole, qblock, krole, kblock):
    # A reference reads only itself; only noisy targets of later blocks read it.
    # Its group (object or -1 background) still passes through the regional rule.
    reference = (krole == REFERENCE) & (((qrole == 3) & (kblock < qblock)) |
                                        ((qrole == REFERENCE) & (qblock == kblock)))
    return allows(qrole, qblock, krole, kblock) | reference


# renderer/parallel/segmented_attention.py
def build_plan(runs, groups, regions, temporal):
    groups = np.asarray(groups)
    regions = np.asarray(regions, dtype=bool)
    total = len(groups)
    role, block, sample = np.empty((3, total), dtype=np.int64)
    for start, stop, r, b, s in runs:
        role[start:stop], block[start:stop], sample[start:stop] = r, b, s
    buckets = {}
    for q in np.flatnonzero(groups != -2):
        key = (role[q], block[q], sample[q], groups[q], regions[q].tobytes())
        buckets.setdefault(key, []).append(q)
    segments = []
    for query in buckets.values():
        q = query[0]
        a = groups[q]
        regional = ((a < 0) & (groups < 0)) | ((a >= 0) & (groups == a))
        if a >= 0:
            regional |= regions[:, a]
        regional |= (groups >= 0) & regions[q, np.maximum(groups, 0)]
        visible = temporal(role[q], block[q], role, block)
        keys = np.flatnonzero(visible & regional & (groups != -2) & (sample == sample[q]))
        assert len(keys), (q, role[q], block[q], a)
        segments.append((np.asarray(query), keys))
    return segments, np.flatnonzero(groups == -2)

def on_device(plan, device, start=0, stop=None):
    import torch

    segments, padding = plan
    selected = []
    for query, keys in segments:
        keep = query >= start
        if stop is not None:
            keep &= query < stop
        if keep.any():
            selected.append((torch.as_tensor(query[keep] - start, device=device),
                             torch.as_tensor(keys, device=device)))
    keep = padding >= start
    if stop is not None:
        keep &= padding < stop
    return selected, torch.as_tensor(padding[keep] - start, device=device)


# renderer/dmd/h3_scene_model.py
def _one_per_sample(conditions, batch):
    if isinstance(conditions, dict):
        values = [conditions]
    else:
        values = [sample[0] if isinstance(sample, (list, tuple)) and len(sample) == 1 else sample
                  for sample in conditions]
    if len(values) != batch or any(not isinstance(value, dict) for value in values):
        raise ValueError('Supply one current block condition per sample')
    return values

def _recent_per_sample(conditions, batch, count):
    if batch == 1 and (not conditions or isinstance(conditions[0], dict)):
        values = [conditions]
    else:
        values = conditions
    if len(values) != batch or any(len(value) != count for value in values):
        raise ValueError('Every real recent clean chunk needs its existing condition')
    return values

def _patchify_image(image):
    channels, height, width = image.shape
    return image.reshape(channels, height//2, 2, width//2, 2).permute(1, 3, 0, 2, 4).reshape(-1, 96)

def _scene_references(first_frame, sample, height, width):
    if first_frame is None:
        return []
    return [dict(rows=_patchify_image(first_frame[sample, :, 0]), latent_h=height,
                 latent_w=width, group=-1, block=-1, scene_reference_kind='first_frame')]

class H3SceneModel(nn.Module):
    def __init__(self, generator, *, image_size=(480, 832)):
        super().__init__()
        if generator.stage != 'stage_1':
            raise ValueError('Scene conditioning requires the actual causal Stage1 BoxModel')
        self.generator, self.image_size = generator, tuple(image_size)

    def forward(self, noisy, t, conditions, clean_history, recent_conditions, first_frame,
                memory4, camera5=None, camera5_K=None, *, r=None, block_index=None,
                position_origin=None, scene_history=None):
        # Camera arguments are accepted for caller compatibility, never injected into DiT.
        del camera5, camera5_K
        if noisy.ndim != 5 or noisy.shape[1:3] != (24, 5) or tuple(noisy.shape[-2:]) != (30, 52):
            raise ValueError('Current noisy H3 block must be [B,24,5,30,52]')
        batch, _, _, height, width = noisy.shape
        if (clean_history.ndim != 5 or clean_history.shape[:2] != (batch, 24)
                or clean_history.shape[-2:] != (height, width) or clean_history.shape[2] % 5
                or clean_history.shape[2] > 5):
            raise ValueError('Supply only the immediately preceding complete H3 block, or empty history')
        count = clean_history.shape[2]//5
        current = _one_per_sample(conditions, batch)
        previous = _recent_per_sample(recent_conditions, batch, count)
        if first_frame is not None:
            if first_frame.ndim == 4:
                first_frame = first_frame[:, :, None]
            if first_frame.shape != (batch, 24, 1, height, width):
                raise ValueError('Full first-frame reference must be [B,24,1,30,52] or None')
        if memory4 is not None:
            raise ValueError('Static scene mode does not accept RepEncoder memory')
        if position_origin is not None:
            raise ValueError('Static scene mode uses fixed local temporal positions')
        if scene_history is None:
            scene_history = [None]*batch
        elif isinstance(scene_history, dict):
            scene_history = [scene_history]
        if len(scene_history) != batch:
            raise ValueError('Need zero or one full scene reference per sample')
        targets = ([int(condition['block_index']) for condition in current] if block_index is None
                   else torch.as_tensor(block_index).reshape(-1).expand(batch).tolist())
        first_blocks = [index-count for index in targets]
        if min(first_blocks) < 0:
            raise ValueError('Recent-history positions cannot precede the supplied cache timeline')
        first_frame = None if first_frame is None else first_frame.to(noisy.device)
        packed = []
        for sample in range(batch):
            window = [dict(condition) for condition in [*previous[sample], current[sample]]]
            if any(condition.get('memory_references') or condition.get('memory_pool') for condition in window):
                raise ValueError('Entity/background memory supplements are not scene-memory inputs')
            for condition in window:
                for key in ('boxes', 'audio'):
                    condition[key] = condition[key].to(noisy.device)
            references = _scene_references(first_frame, sample, height, width)
            reference = scene_history[sample]
            if reference is not None and reference.get('reference_kind') == 'static_scene_blocks':
                history = reference['blocks']
                if len(history) not in (1, 2) or len({ref['source_block'] for ref in history}) != len(history):
                    raise ValueError('Need one or two distinct historical blocks')
                for slot, ref in enumerate(history):
                    if (ref.get('reference_kind') != 'static_scene_block'
                            or ref.get('group') != -1 or ref.get('block') != -3+slot
                            or (ref.get('latent_t'), ref.get('latent_h'), ref.get('latent_w')) != (5, 30, 52)
                            or not 0 <= ref['source_block'] < targets[sample]-1
                            or ref['rows'].shape != (1950, 96)
                            or not torch.isfinite(ref['rows']).all() or 'keep' in ref):
                        raise ValueError('Need complete nonrecent historical blocks, without instance masks')
                    references.append(dict(ref, rows=ref['rows'].to(noisy.device)))
            elif reference is not None:
                if (reference.get('reference_kind') != 'static_scene_history'
                        or reference.get('group') != -1 or reference.get('block') != -2
                        or not 0 <= reference['source_block'] < targets[sample]-1
                        or not 0 <= reference['source_slot'] < 5
                        or (reference['source_block'] == 0 and reference['source_slot'] == 0)
                        or reference['rows'].shape != (390, 96)
                        or not torch.isfinite(reference['rows']).all()
                        or 'keep' in reference):
                    raise ValueError('Need one complete nonrecent historical latent, without instance masks')
                references.append(dict(reference, rows=reference['rows'].to(noisy.device)))
            if references:
                window[0]['memory_references'] = references
            packed.append(window)
        clean_history = clean_history.to(noisy)
        # Native masks exclude current clean and every other block's noisy stream.
        # Real clean history never attends to noisy streams, so no indirect path exists.
        clean = torch.cat((clean_history, torch.zeros_like(noisy)), dim=2)
        full_noisy = torch.cat((torch.zeros_like(clean_history), noisy), dim=2)
        # Keep current/previous positions bounded; original source times stay in audit metadata.
        # Reference blocks -1/-2 are distinct visibility slots, not physical timestamps.
        # Dropping previous content must not turn a continuation into the opening block.
        local_starts = [1 if count == 0 and target > 0 else 0 for target in targets]
        prediction = self.generator(packed[0] if batch == 1 else packed, full_noisy, t,
            t if r is None else r, clean=clean, block_index=local_starts, position_origin=None)
        return prediction[:, :, -5:]

class Grid:
    _INTERP = 32
    _T_GROUP = 5
    _FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
    _FRAME_RESCALE = 5.0 / 3.0
    _SEQ_ALIGN = 64

# renderer/runtime/code/diffsynth/pipelines/minimax_h3_audio_video.py
    def _aligned_seq_len(self, used: int) -> int:
        return ((used + self._SEQ_ALIGN - 1) // self._SEQ_ALIGN) * self._SEQ_ALIGN

    def _axis_from_sqrt_area(self, dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
        ratio = dim / sqrt_area
        left = (1.0 - ratio) * 0.5
        right = left + ratio
        grid = np.linspace(left, right, dim // patch, endpoint=False) * self._INTERP
        return torch.from_numpy(grid).to(torch.float64)

    def _video_t_grid(self, n: int, origin: float) -> torch.Tensor:
        spans = torch.tensor([self._FRAME_RESCALE * self._FRAME_PER_TOKEN[k % self._T_GROUP] for k in range(n)], dtype=torch.float64)
        return origin + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])

    def _temporal_position_span(self, temporal_length: int) -> float:
        spans = np.ones(int(temporal_length), dtype=np.float64) * self._FRAME_RESCALE
        for token_index in range(self._T_GROUP):
            spans[token_index::self._T_GROUP] *= self._FRAME_PER_TOKEN[token_index]
        return float(spans.sum())

    def _video_t_span(self, n: int) -> float:
        return sum(self._FRAME_RESCALE * self._FRAME_PER_TOKEN[k % self._T_GROUP] for k in range(n))

    def _frame_grid(self, latent_h: int, latent_w: int, sqrt_area):
        h_grid = self._axis_from_sqrt_area(latent_h, 2, sqrt_area)
        w_grid = self._axis_from_sqrt_area(latent_w, 2, sqrt_area)
        hh, ww = torch.meshgrid(h_grid, w_grid, indexing="ij")
        return torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1), w_grid

    def _video_grid(self, latent_t: int, frame: torch.Tensor, origin: float) -> torch.Tensor:
        video_g = torch.empty(latent_t, frame.shape[0], 3, dtype=torch.float64)
        video_g[:, :, 0] = self._video_t_grid(latent_t, origin)[:, None]
        video_g[:, :, 1:] = frame[None]
        return video_g.reshape(-1, 3)

    def _audio_w_axis(self, w_grid: torch.Tensor, audio_t: int, audio_rows: int) -> torch.Tensor:
        return torch.cat([torch.full((audio_t,), float(w_grid[0]), dtype=torch.float64),
                          torch.full((audio_rows - audio_t,), float(w_grid[-1]), dtype=torch.float64)])

    def _build_packed_ref2va(self, text_len, latent_t, latent_h, latent_w, audio_t, ref_blocks, audio_channel=2):
        """ref2va layout: [text | ref_0 | ref_1 | ... | target_audio | target_video | pad]"""
        ph, pw = latent_h // 2, latent_w // 2
        target_frame_rows = ph * pw
        target_video_rows = latent_t * target_frame_rows
        target_audio_rows = audio_t * audio_channel

        block_dims, total_ref_visual_rows, total_ref_audio_rows = [], 0, 0
        for b in ref_blocks:
            kind = b["kind"]
            info = {"kind": kind, "visual_rows": 0, "audio_rows": 0, "ref_audio_t": int(b.get("ref_audio_t", 0))}
            if kind in ("image", "video", "video_audio"):
                lt_r, lh_r, lw_r = int(b["latent_t"]), int(b["latent_h"]), int(b["latent_w"])
                info.update(visual_rows=lt_r * (lh_r // 2) * (lw_r // 2), latent_t=lt_r, latent_h=lh_r, latent_w=lw_r)
                total_ref_visual_rows += info["visual_rows"]
                info["audio_rows"] = info["ref_audio_t"] * audio_channel
                total_ref_audio_rows += info["audio_rows"]
            elif kind == "audio":
                info["audio_rows"] = info["ref_audio_t"] * audio_channel
                total_ref_audio_rows += info["audio_rows"]
            else:
                raise ValueError(f"unknown ref kind: {kind}")
            block_dims.append(info)

        used = text_len + total_ref_visual_rows + total_ref_audio_rows + target_audio_rows + target_video_rows
        seq_len = self._aligned_seq_len(used)

        g = torch.zeros(seq_len, 3, dtype=torch.float64)
        g[0:text_len, 0] = torch.arange(text_len, dtype=torch.float64)
        token_tags = torch.full((seq_len,), -1, dtype=torch.long)
        token_tags[0:text_len] = 1

        # Iterate through ref blocks, placing them contiguously.
        cursor, t_cursor = text_len, float(text_len)
        ref_visual_pos_parts, ref_audio_pos_parts = [], []
        # Target w_grid used for audio W-axis (channel separation)
        target_sqrt_area = float(np.sqrt(latent_h * latent_w))
        target_w_grid = self._axis_from_sqrt_area(latent_w, 2, target_sqrt_area)

        for info in block_dims:
            kind = info["kind"]
            if kind == "image":
                v_rows, lh_r, lw_r = info["visual_rows"], info["latent_h"], info["latent_w"]
                # Own spatial grid
                sqrt_area = float(np.sqrt(lh_r * lw_r))
                frame, w_grid = self._frame_grid(lh_r, lw_r, sqrt_area)
                sl = slice(cursor, cursor + v_rows)
                g[sl, 0] = t_cursor
                g[sl, 1:] = frame
                token_tags[sl] = 0
                ref_visual_pos_parts.append(torch.arange(sl.start, sl.stop))
                cursor += v_rows
                t_cursor += 1.0

            elif kind in ("video", "video_audio"):
                a_rows, v_rows, ref_at = info["audio_rows"], info["visual_rows"], info["ref_audio_t"]
                lt_r, lh_r, lw_r = info["latent_t"], info["latent_h"], info["latent_w"]
                sqrt_area = float(np.sqrt(lh_r * lw_r))
                frame, rv_w_grid = self._frame_grid(lh_r, lw_r, sqrt_area)

                audio_sl = slice(cursor, cursor + a_rows)
                visual_sl = slice(audio_sl.stop, audio_sl.stop + v_rows)

                a_t_grid = t_cursor + torch.arange(ref_at, dtype=torch.float64)
                g[audio_sl, 0] = a_t_grid.repeat(audio_channel)
                if ref_at:
                    # W-axis uses THIS reference video's own grid, not the target's.
                    g[audio_sl, 2] = self._audio_w_axis(rv_w_grid, ref_at, a_rows)
                    token_tags[audio_sl] = 2
                    ref_audio_pos_parts.append(torch.arange(audio_sl.start, audio_sl.stop))

                g[visual_sl] = self._video_grid(lt_r, frame, t_cursor)
                token_tags[visual_sl] = 0
                ref_visual_pos_parts.append(torch.arange(visual_sl.start, visual_sl.stop))

                cursor = visual_sl.stop
                t_cursor += max(float(ref_at), self._video_t_span(lt_r))

            elif kind == "audio":
                a_rows, ref_at = info["audio_rows"], info["ref_audio_t"]
                sl = slice(cursor, cursor + a_rows)
                a_t_grid = t_cursor + torch.arange(ref_at, dtype=torch.float64)
                g[sl, 0] = a_t_grid.repeat(audio_channel)
                if ref_at:
                    g[sl, 2] = self._audio_w_axis(target_w_grid, ref_at, a_rows)
                    token_tags[sl] = 2
                    ref_audio_pos_parts.append(torch.arange(sl.start, sl.stop))
                cursor += a_rows
                t_cursor += float(ref_at)

        # Target audio + target video after ref blocks
        target_audio_sl = slice(cursor, cursor + target_audio_rows)
        target_video_sl = slice(target_audio_sl.stop, target_audio_sl.stop + target_video_rows)

        # Target spatial grid (own)
        frame_t, w_grid_t = self._frame_grid(latent_h, latent_w, target_sqrt_area)
        g[target_video_sl] = self._video_grid(latent_t, frame_t, t_cursor)

        target_audio_t_grid = t_cursor + torch.arange(audio_t, dtype=torch.float64)
        g[target_audio_sl, 0] = target_audio_t_grid.repeat(audio_channel)
        g[target_audio_sl, 2] = self._audio_w_axis(w_grid_t, audio_t, target_audio_rows)

        # Build combined img_pos / audio_pos
        target_video_pos = torch.arange(target_video_sl.start, target_video_sl.stop)
        target_audio_pos = torch.arange(target_audio_sl.start, target_audio_sl.stop)

        if ref_visual_pos_parts:
            img_pos = torch.cat(ref_visual_pos_parts + [target_video_pos])
        else:
            img_pos = target_video_pos
        if ref_audio_pos_parts:
            audio_pos = torch.cat(ref_audio_pos_parts + [target_audio_pos])
        else:
            audio_pos = target_audio_pos

        token_tags[img_pos] = 0
        token_tags[target_audio_sl] = 2

        text_pos = torch.arange(0, text_len)
        cu = torch.tensor([0, used, seq_len], dtype=torch.int32)

        return {
            "img_pos": img_pos, "audio_pos": audio_pos, "text_pos": text_pos,
            "img_position_ids": g[None], "token_tags": token_tags, "cu_seqlens": cu,
            "seq_len": seq_len,
        }

class Packing:

# renderer/native_h3/model.py
    def _pack_sample(self, conditions, noisy, t, r=None, *, clean=None, block_index=0, position_origin=None):
        streaming = self.stage == 'stage_1'
        conditions = conditions if streaming else [conditions]
        device = noisy.device
        frames, height, width = noisy.shape[2:]
        pieces, tags, times, positions, runs, output_indices = [], [], [], [], [], []
        projection_indices = {'video': [], 'audio': []}
        cursor = 0
        origin = (len(conditions[0]['prompt']) + self.builder._video_t_span(5)
                  if position_origin is None else position_origin)

        def append(value, tag, tid, pos, role, block, projection=None):
            nonlocal cursor
            n = len(value)
            if projection is not None:
                projection_indices[projection].append(len(pieces))
            pieces.append(value if projection is not None else value.to(torch.bfloat16))
            tags.append(tag.to(device).long() if torch.is_tensor(tag) else torch.full((n,),tag,device=device))
            times.append(torch.full((n,),tid,device=device,dtype=torch.long))
            positions.append(pos)
            runs.append((cursor,cursor+n,role,block))
            if role == 3:
                output_indices.append(torch.arange(cursor,cursor+n,device=device))
            cursor += n

        for i,c in enumerate(conditions):
            tags_in = c['text_token_tags']
            if tags_in.shape != (len(c['prompt']),):
                raise ValueError('Qwen features and modality tags disagree')
            count = 5 if streaming else frames
            ref = dict(kind='video',latent_t=c.get('box_t',5),latent_h=c['box_h'],latent_w=c['box_w'],ref_audio_t=0)
            packed = self.builder._build_packed_ref2va(len(c['prompt']),count,height,width,len(c['audio'])//2,[ref])
            ntext, nbox, naudio = len(c['prompt']),len(c['boxes']),len(c['audio'])
            prefix = ntext+nbox+naudio
            nvideo = count*(height//2)*(width//2)
            pos = packed['img_position_ids'][0,:prefix+nvideo].to(device)
            if streaming:
                # Translate the complete local layout: preserve box/video/text
                # relative positions while putting video on the absolute timeline.
                pos[:,0] += origin - (ntext+self.builder._video_t_span(5)) + (block_index+i)*self.builder._video_t_span(5)
            text = self.dit.condition_proj(c['prompt'].to(device,torch.bfloat16))
            text_lengths = c['text_lengths']
            cu = torch.tensor([0,*text_lengths],device=device,dtype=torch.int32).cumsum(0,dtype=torch.int32)
            text = self.dit.token_refiner(text,cu_seqlens=cu,max_seqlen=max(text_lengths))
            append(text,tags_in,0,pos[:ntext],0,i+block_index)
            if streaming and self.max_additional_tokens:
                additional = sum(text_lengths[1:])
                if additional > self.max_additional_tokens or len(text_lengths) - 1 > self.max_objects:
                    raise ValueError(f'Label capacity exceeded: tokens={additional}/{self.max_additional_tokens}, '
                                     f'objects={len(text_lengths)-1}/{self.max_objects}')
                padding = self.max_additional_tokens - additional
                if padding:
                    # Refine only real labels; preserve every real token's original position.
                    append(text.new_zeros(padding, text.shape[-1]), 1, 0,
                           pos.new_zeros(padding, pos.shape[-1]), 4, i+block_index)
            append(c['boxes'],0,1,pos[ntext:ntext+nbox],0,i+block_index,projection='video')
            append(c['audio'],2,2,pos[ntext+nbox:prefix],1,i+block_index,projection='audio')
            if streaming:
                if clean is None:
                    raise ValueError('Stage1 requires an explicit clean history copy')
                if not self.prune_unused_scene_streams or i < len(conditions)-1:
                    append(patchify_video(clean[:,:,i*5:(i+1)*5]),
                           0,0,pos[prefix:],2,i+block_index,projection='video')
            target = noisy[:,:,i*5:(i+1)*5] if streaming else noisy
            if not streaming or not self.prune_unused_scene_streams or i == len(conditions)-1:
                append(patchify_video(target),0,3 if streaming else 0,
                       pos[prefix:],3,i+block_index,projection='video')

        # Native Ref2VA grids: image references or complete five-latent scene blocks.
        # Negative block IDs distinguish the first frame and the two historical slots.
        objects = conditions[0]['object_spatial_mask'].shape[1]
        references = [r for r in conditions[0].get('memory_references') or () if r['group'] < objects]
        if len({(r['group'], r['block'], r.get('source_slot', 0)) for r in references}) != len(references):
            raise ValueError('Each reference needs a distinct (group, source block, latent slot)')
        reference_groups = []
        for ref in references:
            k = len(reference_groups)
            lh, lw = ref['latent_h'], ref['latent_w']
            frame, _ = self.builder._frame_grid(lh, lw, math.sqrt(lh*lw))
            reference_time = origin-1.-k
            if ref.get('reference_kind') == 'picture':
                reference_time = origin - 1.
            if ref.get('reference_kind') == 'static_scene_block':
                # Keep all five latent times and native XY; source age never changes RoPE scale.
                frame = frame.repeat(5, 1)
                temporal = torch.as_tensor(self.builder._video_t_grid(
                    5, origin+ref['block']*self.builder._video_t_span(5)), dtype=frame.dtype)
                reference_time = temporal.repeat_interleave(lh//2*(lw//2)).reshape(-1, 1)
            if ref.get('reference_kind') == 'instance_history':
                y0, x0, y1, x1 = ref['region_bounds_yxyx']
                spatial = frame.reshape(lh//2, lw//2, 2)
                center = (spatial[y0, x0]+spatial[y1-1, x1-1])/2
                frame = frame-center
                # A shared reference time segment, two blocks before the target;
                # preserve within-block native timing without encoding source age/ID.
                span = self.builder._video_t_span(5)
                target_block = block_index+len(conditions)-1
                reference_time = self.builder._video_t_grid(5, origin+(target_block-2)*span)[ref['source_slot']]
            rows, keep = ref['rows'], ref.get('keep')
            if rows.shape != (len(frame), 96):
                raise ValueError('Reference rows differ from their latent grid')
            if keep is not None:
                rows, frame = rows[keep.to(rows.device)], frame[keep.cpu()]
            if not len(rows):
                continue  # e.g. a first frame fully covered by boxes
            time_grid = (reference_time if torch.is_tensor(reference_time)
                         else frame.new_full((len(frame), 1), float(reference_time)))
            pos = torch.cat((time_grid, frame), 1).to(device)
            append(rows, 0, 1, pos, REFERENCE, ref['block'], projection='video')
            reference_groups.append(ref['group'])

        # These projections are FSDP leaves: every peer must call each once per sample.
        for kind, indices in projection_indices.items():
            lengths = [len(pieces[index]) for index in indices]
            rows = torch.cat([pieces[index] for index in indices]).float()
            projected = getattr(self.dit, f'{kind}_patch_proj')(rows).to(torch.bfloat16)
            for index, value in zip(indices, projected.split(lengths), strict=True):
                pieces[index] = value

        video_t = torch.as_tensor(t,device=device).reshape(1).float()
        prefix_times = torch.tensor([1.,.999,float(conditions[0]['audio_t'])],device=device)
        all_times = torch.cat((prefix_times,video_t)) if streaming else torch.cat((video_t,prefix_times[1:]))
        temb = self.dit.time_embedder(all_times,dtype=torch.float32)
        if streaming:
            target_times = torch.cat((prefix_times,torch.as_tensor(r,device=device).reshape(1).float()))
            temb = .75*temb + .25*self.dit.delta_embedding(target_times,dtype=torch.float32)
        hidden, inverse = torch.cat(pieces),torch.cat(times)
        rope = self.dit.rope(torch.cat(positions)[None])
        return hidden, inverse, torch.cat(tags), rope, runs, torch.cat(output_indices), temb, reference_groups
