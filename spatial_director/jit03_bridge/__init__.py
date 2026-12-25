"""Experimental single-GPU JiT Stage 1 bridge for Comfy MiniMaxH3Model with AdaLN curves.

Caller owns ModelPatcher lifetime, student injection, encoders, bounded attention
and scheduler. No model loads, global patches, weights or network access.
"""
from types import SimpleNamespace
import torch
from torch import nn
from . import native as n
from .pictures import Picture, validate, attach

TIME_BACKEND = 'PRUNED_CURVE_MIX_APPROX'

def table_check(dit, device):
    """Compare with the table interpolation used in the installed Comfy forward."""
    times = [0., .1, .25, .5, .999, 1.]
    e = n.MiniMaxH3ComfyPrunedTimeEmbedder(lambda: dit.adaln_t_table)
    ref = e(torch.tensor(times,device=device),dtype=torch.float32)
    table = dit.adaln_t_table.to(device=device)
    pos = torch.tensor(times, device=device, dtype=torch.float32).clamp(0, 1) * (table.shape[0] - 1)
    i0 = pos.floor().long().clamp(max=table.shape[0] - 2)
    actual = torch.lerp(table[i0], table[i0 + 1], (pos - i0).unsqueeze(1))
    torch.testing.assert_close(actual,ref,rtol=1e-6,atol=1e-6)
    if not torch.isfinite(ref).all():
        raise ValueError('Nonfinite time embeddings')
    return float((actual-ref).abs().max())

def _facade(base):
    if not getattr(base,'use_adaln_curves',False) or tuple(base.adaln_t_table.shape)!=(1025,8):
        raise ValueError('This bridge is only for 1025x8 curve checkpoints')
    if any(getattr(layer.adaln_proj,'apply_silu',None) is not False
           for layer in [*base.blocks,base.final_layer]):
        raise ValueError('Unexpected AdaLN activation, avoid double SiLU')
    if base.final_layer.video_out.out_features != base.final_layer.video_dim:
        raise ValueError('Expected single H3 output head without PDD banks')
    embed = n.MiniMaxH3ComfyPrunedTimeEmbedder(lambda: base.adaln_t_table)
    def refine(x, *, cu_seqlens, max_seqlen):
        lens = cu_seqlens.diff().tolist()
        if not lens or min(lens)<=0 or sum(lens)!=len(x) or max(lens)!=max_seqlen:
            raise ValueError('Invalid independent Qwen groups')
        return torch.cat([base.token_refiner(part.contiguous()) for part in x.split(lens)],0)
    return SimpleNamespace(time_embedder=embed,delta_embedding=embed,
        video_patch_proj=base.video_patch_proj,audio_patch_proj=base.audio_patch_proj,
        condition_proj=base.condition_proj,token_refiner=refine,
        rope=lambda pos:base.rope_freqs(pos[0],pos.device))

def _plan(cs, runs, refs, total, device, gates=None):
    gates=gates or {}
    count=cs[0]['object_spatial_mask'].shape[1]
    if count>512:
        raise ValueError('Track union exceeds 512')
    groups=torch.full((total,),-1,dtype=torch.long)
    regions=torch.zeros(total,max(count+len(gates),1),dtype=torch.bool)
    ids=sorted({b for a,z,role,b in runs if role!=n.REFERENCE})
    for c,idx in zip(cs,ids,strict=True):
        spatial=c['object_spatial_mask'].cpu().bool()
        gr=c['text_groups'].cpu().long()
        sub=[(a,z,role) for a,z,role,b in runs if b==idx and role!=n.REFERENCE]
        start,end,_=sub[0]
        if (gr.shape!=(end-start,) or spatial.shape!=(1950,count)
                or (gr>=count).any() or (gr< -1).any()):
            raise ValueError('Invalid labels or spatial mask')
        groups[start:end]=gr
        for a,z,role in sub:
            if role==4: groups[a:z]=-2
            if role in (2,3): regions[a:z,:count]=spatial
    target=[(a,z) for a,z,role,b in runs if role==3]
    if len(target)!=1: raise ValueError('Requires a single target block')
    start,stop=target[0]
    extra={block:count+i for i,block in enumerate(sorted(gates))}
    for (a,z,block),group in zip([(a,z,b) for a,z,role,b in runs if role==n.REFERENCE],refs,strict=True):
        if block in gates:
            col,gate=gates[block]
            if group!=col or not 0<=group<count: raise ValueError('Picture group mismatch')
            groups[a:z]=extra[block]
            regions[start:stop,extra[block]]=gate
        elif group!=-1 or block not in (-1,-2,-3):
            raise ValueError('Invalid scene reference')
    plan=n.build_plan([(*run,0) for run in runs],groups.numpy(),regions.numpy(),n.memory_allows)
    return n.on_device(plan,device)

def _attention(attn, plan, kernel, rotations=None):
    def call(x, *, rope_freqs, transformer_options):
        # Contiguous Comfy Q,K,V banks, including installed projection hooks.
        s,h,d=len(x),attn.heads,attn.head_dim
        q,k,v=attn.qkv_proj(x).reshape(s,3,h,d).unbind(1)
        if rope_freqs.shape[0]!=s or rope_freqs.shape[1]>d:
            raise ValueError('Bad rotary angles')
        if rotations is None:
            q=n._apply_rope(attn.q_norm(q),rope_freqs)
            k=n._apply_rope(attn.k_norm(k),rope_freqs)
        else:
            from comfy import model_management, quant_ops
            qw=model_management.cast_to(attn.q_norm.weight,device=x.device)
            kw=model_management.cast_to(attn.k_norm.weight,device=x.device)
            q,k=quant_ops.ck.rms_rope_split_half(q.unsqueeze(0),k.unsqueeze(0),rotations,qw,kw,
                                                 epsilon=attn.q_norm.eps,rot_dim=rope_freqs.shape[-1])
            q,k=q[0],k[0]
        # Kernel gets [1,heads,seq,dim]. It must apply 1/sqrt(dim) once.
        q,k,v=(u.transpose(0,1).unsqueeze(0) for u in (q,k,v))
        out=kernel(q,k,v,plan)
        if out.shape!=q.shape or out.dtype!=q.dtype or out.device!=q.device:
            raise ValueError('Regional attention shape/dtype/device mismatch')
        return attn.out_proj(out[0].transpose(0,1).reshape(s,h*d))
    return call

class Generator(nn.Module,n.Packing):
    stage='stage_1'
    prune_unused_scene_streams=True
    max_additional_tokens=512
    max_objects=512

    def __init__(self, base, kernel, device, before_block=None, transformer_options=None, *, trial='stock', pictures=()):
        super().__init__()
        if trial not in ('stock','boxes_only','pictures'):
            raise ValueError('Unknown JiT Picture trial')
        self.pictures=tuple(pictures)
        validate(self.pictures)
        if bool(self.pictures)!=(trial=='pictures'):
            raise ValueError('Pictures are required only for the pictures trial')
        self.trial=trial
        # The original rollout uses next(model.parameters()).device. A zero-sized
        # marker keeps this accurate with offloaded layers. No base registration.
        self.marker=nn.Parameter(torch.empty(0,device=device),requires_grad=False)
        object.__setattr__(self,'base',base)
        self.dit=_facade(base)
        self.builder=n.Grid()
        self.kernel=kernel
        self.before_block=before_block
        self.transformer_options=transformer_options or {}

    def forward(self, conditions, noisy, t, r, *, clean, block_index, position_origin):
        if noisy.shape[0]!=1 or len(conditions) not in (1,2) or noisy.device!=self.marker.device:
            raise ValueError('One sample on the active device, zero or one recent block')
        if self.trial=='stock' and not conditions[0].get('memory_references'):
            raise ValueError('A real encoded first frame is required')
        if self.trial=='stock' and not any(x.get('scene_reference_kind')=='first_frame' for x in conditions[0]['memory_references']):
            raise ValueError('Missing first frame')
        for c in conditions:
            if (c['boxes'].shape!=(1950,96) or c['audio'].ndim!=2 or c['audio'].shape[1]!=32
                or len(c['audio'])%2 or not len(c['audio']) or sum(c['text_lengths'])!=len(c['prompt'])
                or len(c['track_ids'])!=len(c['text_lengths'])-1):
                raise ValueError('Expected native block, stereo audio and raw grouped prompt')
        if len(conditions)==2 and conditions[0]['track_ids']!=conditions[1]['track_ids']:
            # Inputs must be raw, unaligned encoder results. Align once here.
            conditions=list(n.align_live_tracks(*conditions))
        conditions,gates=attach(conditions,self.pictures,noisy.device,n._patchify_image)
        with torch.autocast(device_type=noisy.device.type,enabled=False):
            hidden,inv,tags,angles,runs,out,emb,refs=self._pack_sample(
                conditions,noisy,t,r,clean=clean,block_index=int(block_index[0]),
                position_origin=position_origin)
            if (tags<0).any() or (tags>2).any(): raise ValueError('Unknown modality')
            plan=_plan(conditions,runs,refs,len(hidden),hidden.device,gates)
            combined=inv*3+tags
            rotations=None
            if hidden.is_cuda:
                from comfy.ldm.minimax.model import rope_rotation_table
                rotations=rope_rotation_table(angles,hidden.dtype)
            # One tensor index per token is supported by Comfy _mod_row.
            segments=[(0,len(hidden),combined)]
            prefetch=None
            options=dict(self.transformer_options)
            if hidden.is_cuda:
                from comfy import model_prefetch
                prefetch=model_prefetch.make_prefetch_queue(list(self.base.blocks),hidden.device,options)
            try:
                for i,layer in enumerate(self.base.blocks):
                    if hidden.is_cuda:
                        model_prefetch.prefetch_queue_pop(prefetch,hidden.device,layer,malloc_scope='block')
                    if self.before_block is not None: self.before_block(i,layer)
                    options['block_index']=i
                    hidden=layer(hidden,emb,segments,angles,transformer_options=options,
                                 attention=_attention(layer.attn,plan,self.kernel,rotations))
            finally:
                if hidden.is_cuda:
                    model_prefetch.prefetch_queue_pop(prefetch,hidden.device,None,malloc_scope='block')
            if len(out)!=1950: raise ValueError('Expected a single current video block')
            final=self.base.final_layer
            shift,scale=final.adaln_proj(emb)
            h=n._modulate_scale_shift(final.norm(hidden.index_select(0,out)),shift,scale,inv[out])
            rows=final.video_out(h.float())
            result=n.unpatchify_video(rows,5,30,52).float()
            if result.shape!=(1,24,5,30,52) or not torch.isfinite(result).all():
                raise ValueError('Invalid H3 velocity')
            return result

def make_scene_model(dit,kernel,device,*,before_block=None,transformer_options=None,trial='stock',pictures=()):
    """dit = the actual loaded diffusion_model with scoped student hooks active.
    kernel(q,k,v,(segments,padding)) -> [1,H,S,D]. Adapt the existing local fallback.
    """
    return n.H3SceneModel(Generator(dit,kernel,device,before_block,transformer_options,trial=trial,pictures=pictures))
