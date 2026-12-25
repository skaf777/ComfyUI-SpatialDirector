"""JiT regional attention plan, adapted from Tencent JiT-World (Apache-2.0).

Derived from renderer/parallel/segmented_attention.py and
renderer/native_h3/stage1_attention.py, revision 5a357f2. Modified to keep
the single-device plan local and to use PyTorch's selected SDPA backend.
See JiT-World-LICENSE.txt.
"""
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention


def memory_allows(qrole, qblock, krole, kblock):
    own = qblock == kblock
    ordinary = ((own & (qrole <= 1) & (krole <= qrole)) |
                ((qrole == 2) & ((own & (krole <= 1)) |
                                  ((krole == 2) & (kblock <= qblock)))) |
                ((qrole == 3) & ((own & (krole <= 1)) |
                                  ((krole == 2) & (kblock < qblock) & (kblock >= qblock - 5)) |
                                  (own & (krole == 3)))))
    reference = (krole == 5) & (((qrole == 3) & (kblock < qblock)) |
                                ((qrole == 5) & own))
    return ordinary | reference


def build_plan(runs, groups, regions):
    """Group query rows with identical allowed keys, without a square mask."""
    groups = np.asarray(groups, dtype=np.int64)
    regions = np.asarray(regions, dtype=bool)
    total = len(groups)
    if regions.ndim != 2 or regions.shape[0] != total:
        raise ValueError('JiT attention region rows do not match token rows')
    if np.any(groups < -2) or np.any(groups >= regions.shape[1]):
        raise ValueError('JiT attention group is outside the region columns')
    role, block, sample = np.empty((3, total), dtype=np.int64)
    end = 0
    for start, stop, r, b, s in runs:
        if start != end or not start < stop <= total or r not in range(6):
            raise ValueError('Invalid JiT attention runs')
        role[start:stop], block[start:stop], sample[start:stop] = r, b, s
        end = stop
    if end != total:
        raise ValueError('JiT attention runs do not cover token rows')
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
        if regions.shape[1]:
            regional |= (groups >= 0) & regions[q, np.maximum(groups, 0)]
        keys = np.flatnonzero(memory_allows(role[q], block[q], role, block) & regional &
                              (groups != -2) & (sample == sample[q]))
        if not len(keys):
            raise ValueError('JiT attention query has no permitted keys')
        segments.append((np.asarray(query), keys))
    return segments, np.flatnonzero(groups == -2)


def on_device(plan, device):
    segments, padding = plan
    return ([(torch.as_tensor(q, device=device), torch.as_tensor(k, device=device))
             for q, k in segments], torch.as_tensor(padding, device=device))


def _streaming_attention(q, k, v, query_chunk=128, key_chunk=512, head_chunk=4, scale=None, bias=None):
    """Exact online softmax with bounded query, key and head tiles."""
    out = torch.empty_like(q)
    if scale is None:
        scale = q.shape[-1] ** -0.5
    for head in range(0, q.shape[1], head_chunk):
        for start in range(0, q.shape[2], query_chunk):
            query = q[:, head:head + head_chunk, start:start + query_chunk].float()
            shape = query.shape[:-1] + (1,)
            maximum = torch.full(shape, -torch.inf, dtype=torch.float32, device=q.device)
            denominator = torch.zeros(shape, dtype=torch.float32, device=q.device)
            accum = torch.zeros_like(query)
            for key in range(0, k.shape[2], key_chunk):
                keys = k[:, head:head + head_chunk, key:key + key_chunk].float()
                values = v[:, head:head + head_chunk, key:key + key_chunk].float()
                scores = torch.matmul(query, keys.transpose(-2, -1)) * scale
                if bias is not None:
                    scores = scores + bias[..., key:key + key_chunk].float()
                new_maximum = torch.maximum(maximum, scores.amax(dim=-1, keepdim=True))
                old_factor = torch.exp(maximum - new_maximum)
                weights = torch.exp(scores - new_maximum)
                accum = accum * old_factor + torch.matmul(weights, values)
                denominator = denominator * old_factor + weights.sum(dim=-1, keepdim=True)
                maximum = new_maximum
            out[:, head:head + head_chunk, start:start + query_chunk] = (accum / denominator).to(out.dtype)
    return out


def attention(q, k, v, plan, *, force_streaming=False):
    """Evaluate [batch, rows, heads, dim] with one softmax per allowed key set."""
    if q.shape != k.shape or q.shape != v.shape or q.ndim != 4:
        raise ValueError('JiT attention expects matching four-dimensional Q/K/V')
    result = torch.empty_like(q)
    segments, padding = plan
    for query, keys in segments:
        head_step = (1 if force_streaming else 4) if q.is_cuda else q.shape[2]
        for head in range(0, q.shape[2], head_step):
            end = min(head + head_step, q.shape[2])
            values = [tensor[:, :, head:end].index_select(1, ids).transpose(1, 2)
                      for tensor, ids in ((q, query), (k, keys), (v, keys))]
            if q.is_cuda:
                params = torch.backends.cuda.SDPAParams(*values, None, 0.0, False, False)
                if not force_streaming and torch.backends.cuda.can_use_cudnn_attention(params):
                    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                        value = scaled_dot_product_attention(*values)
                else:
                    value = _streaming_attention(*values)
            elif q.shape[1] > 4096:
                value = _streaming_attention(*values)
            else:
                value = scaled_dot_product_attention(*values)
            result[:, :, head:end].index_copy_(1, query, value.transpose(1, 2))
    if padding.numel():
        result.index_copy_(1, padding, v.index_select(1, padding))
    return result


def bridge_kernel(q, k, v, plan):
    """Adapt the bridge's [batch, heads, rows, dim] layout."""
    return attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), plan).transpose(1, 2)


def bridge_streaming_kernel(q, k, v, plan):
    return attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), plan,
                     force_streaming=True).transpose(1, 2)
