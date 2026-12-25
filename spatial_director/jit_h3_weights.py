"""Experimental native H3 adapter. Never writes to base weights or swaps forward."""
from contextvars import ContextVar
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import torch
from torch.nn import functional as F

SHA = "6f1cdd3d14d57cb71de955bf9f137897dd831a7efeccd263a8f283420ad76f77"
PREFIX = "spatialdirector.jit."
SUFFIXES = ("attn.qkv_proj.q_proj", "attn.qkv_proj.k_proj", "attn.qkv_proj.v_proj",
            "attn.out_proj", "mlp.fc1", "mlp.fc2")


@lru_cache(maxsize=1)
def _load(filename, size, mtime_ns, ctime_ns):
    if size != 1383820977:
        raise ValueError(f"Unexpected JiT checkpoint size: {size}")
    with open(filename, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("JiT lora.pt SHA-256 mismatch")
    state = torch.load(filename, map_location="cpu", weights_only=True, mmap=True)
    if state.get('schema') != 'h3-recording-single-block-dmd-v1' or state.get('configuration', {}).get('lora_rank') != 128:
        raise ValueError('Unsupported JiT checkpoint schema or rank')
    return state["roles"]["adapters"]["student"]


def load_student():
    import folder_paths
    path = Path(folder_paths.models_dir) / "JiT-World" / "lora.pt"
    st = path.stat()
    return _load(str(path), st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def plan(dit, student, *, dims=(5376,7168,14336,128), counts=(50,2)):
    """Preflight all pairs before installing anything. Alternate sizes for tests only."""
    hidden, inner, ffn, rank = dims
    sizes = [(hidden,inner)]*3 + [(inner,hidden),(hidden,ffn*2),(ffn,hidden)]
    used, seen, out = set(), set(), []
    for stem, blocks, count in (("blocks", dit.blocks, counts[0]),
                                ("token_refiner.blocks", dit.token_refiner.blocks, counts[1])):
        if len(blocks) != count:
            raise ValueError(f"Unsupported {stem}: {len(blocks)} blocks, expected {count}")
        for i, block in enumerate(blocks):
            base = f"generator.dit.{stem}.{i}."
            pairs = []
            for name,(ins,outs) in zip(SUFFIXES,sizes):
                keys = [base+name+".lora_"+s+".default.weight" for s in ("A","B")]
                missing = [k for k in keys if k not in student]
                if missing:
                    raise ValueError(f"Missing JiT tensor: {missing[0]}")
                a,b = (student[k] for k in keys)
                if (a.shape != (rank,ins) or b.shape != (outs,rank)
                    or not a.is_floating_point() or not b.is_floating_point()):
                    raise ValueError(f"Invalid JiT pair {keys[0]}: {a.shape}, {b.shape}")
                pairs.append((a,b))
                used.update(keys)
            att,mlp = block.attn, block.mlp
            if att.heads*att.head_dim != inner:
                raise ValueError(f"Unsupported attention size at {base}")
            for layer,(nin,nout) in zip((att.qkv_proj,att.out_proj,mlp.fc1,mlp.fc2),
                                        [(hidden,3*inner),*sizes[3:]]):
                if (getattr(layer,'in_features',None),getattr(layer,'out_features',None)) != (nin,nout):
                    raise ValueError(f"Bad logical dimensions at {base} {type(layer).__name__}: need {nin}->{nout}")
                if id(layer) in seen:
                    raise ValueError("Unexpected shared H3 projection")
                seen.add(id(layer))
            out.append((att,mlp,pairs))
    if used != set(student):
        raise ValueError(f"Unexpected student keys: {sorted(set(student)-used)[:3]}")
    return out


def _linear(x, w):
    return F.linear(x, w.to(device=x.device, dtype=x.dtype))


def _accumulate(y, low, b, scale):
    # Only update a private output buffer. Limit the transient up-projection.
    weight=b.to(device=low.device,dtype=low.dtype)
    for dst,src in zip(y.split(2048,dim=-2),low.split(2048,dim=-2)):
        dst.add_(F.linear(src,weight).to(dst),alpha=scale)
    return y


def _add(y, x, pair, scale):
    a,b = pair
    return _accumulate(y.clone(),_linear(x,a),b,scale)


class Block:
    """Scoped hooks. Original MLP runs unchanged, including its fused fc2 path."""
    def __init__(self, att, mlp, pairs, strength):
        self.att, self.mlp, self.pairs, self.strength = att,mlp,pairs,strength
        self.pending = ContextVar("jit_fc2", default=None)
        self.handles = []

    def qkv(self, mod, args, result):
        # Native H3 outputs all Q, all K, all V in contiguous slices.
        if result.shape[-1] != self.pairs[0][1].shape[0]*3:
            raise RuntimeError("Unexpected H3 QKV width")
        y = result.clone()
        for part,(a,b) in zip(y.chunk(3,dim=-1), self.pairs[:3]):
            _accumulate(part,_linear(args[0],a),b,self.strength)
        return y

    def out_proj(self, mod, args, result):
        return _add(result, args[0], self.pairs[3], self.strength)

    def start(self, mod, args):
        if self.pending.get() is not None:
            raise RuntimeError("Nested JiT MLP execution is unsupported")
        self.pending.set(False)

    def fc1(self, mod, args, result):
        if self.pending.get() is not False:
            raise RuntimeError("JiT expects one fc1 per H3 MLP call")
        z = _add(result, args[0], self.pairs[4], self.strength)
        gate, up = z.chunk(2,dim=-1)
        # Keep only rank=128 activations across the fused operation.
        a2 = self.pairs[5][0]
        weight = a2.to(device=z.device,dtype=z.dtype)
        parts = [F.linear(F.silu(g).mul_(u),weight)
                 for g,u in zip(gate.split(2048,dim=-2),up.split(2048,dim=-2))]
        self.pending.set(torch.cat(parts,dim=-2))
        return z

    def finish(self, mod, args, result):
        low = self.pending.get()
        self.pending.set(None)
        if result is None:  # always_call cleanup when the original MLP raises
            return None
        if not isinstance(low,torch.Tensor):
            raise RuntimeError("H3 backend skipped fc1; JiT projection unavailable")
        return _accumulate(result.clone(),low,self.pairs[5][1],self.strength)

    def install(self):
        for m,func in ((self.att.qkv_proj,self.qkv),(self.att.out_proj,self.out_proj),
                       (self.mlp.fc1,self.fc1)):
            self.handles.append(m.register_forward_hook(func))
        self.handles.append(self.mlp.register_forward_pre_hook(self.start))
        self.handles.append(self.mlp.register_forward_hook(self.finish,always_call=True))

    def remove(self):
        while self.handles:
            self.handles.pop().remove()
        self.pending.set(None)


class Session:
    def __init__(self, entries, strength):
        self.blocks = [Block(*entry,strength) for entry in entries]

    def inject(self, patcher):
        if any(b.handles for b in self.blocks):
            raise RuntimeError("JiT already injected")
        try:
            for b in self.blocks:
                b.install()
        except BaseException:
            self.eject(patcher)
            raise

    def eject(self, patcher):
        for b in reversed(self.blocks):
            b.remove()


def register(model, strength):
    if not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("JiT strength must be 0..1")
    if any(str(k).startswith(PREFIX) for k in getattr(model,"injections",{})):
        raise ValueError("JiT already present upstream")
    if not strength:
        return model
    from comfy.patcher_extension import PatcherInjection
    clone = model.clone()
    dit = clone.model.diffusion_model
    if type(dit).__name__ != 'MiniMaxH3Model':
        raise ValueError(f"Expected native MiniMaxH3Model, got {type(dit).__name__}")
    entries = plan(dit,load_student())
    session = Session(entries,strength)
    key = PREFIX+SHA[:16]+'.'+float(strength).hex()
    clone.set_injections(key, [PatcherInjection(inject=session.inject,eject=session.eject)])
    if not clone.get_injections(key):
        raise RuntimeError("JiT injection registration failed")
    return clone
