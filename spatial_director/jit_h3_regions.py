"""Optional experimental native attention bias. No fallback to a dense CUDA mask."""
from math import log, sqrt
import torch
import torch.nn.functional as F


def picture_rows(layout, refs, region, dims):
    _,t,h,w,_ = layout.signature
    if (t,h*16,w*16) != dims or h%2 or w%2:
        raise ValueError(f"JiT target {dims} does not match H3 {(t,h*16,w*16)}")
    spans = iter([(a,b,k) for a,b,k in layout.segments if k in ('ref_img','ref_audio')])
    def consume(kind, n):
        span = next(spans,None)
        if not span or span[2] != kind or span[1]-span[0] != n:
            raise ValueError("JiT reference span mismatch")
        return span[:2]
    images = []
    videos = []
    for ref in refs:
        kind = ref['kind']
        if kind not in ('image','video','video_audio','audio'):
            raise ValueError(f"Unsupported H3 ref {kind}")
        if kind != 'image' and ref.get('ref_audio_t',0):
            consume('ref_audio',ref['ref_audio_t']*2)
        if kind == 'audio':
            continue
        time = 1 if kind == 'image' else ref['latent_t']
        n = time * (ref['latent_h']//2) * (ref['latent_w']//2)
        a,b = consume('ref_img',n)
        if kind == 'image':
            images.append((a,b))
        else:
            videos.append(time)
    if next(spans,None) or not videos or videos[0] != t:
        raise ValueError("JiT requires an aligned Video 1")
    a,b,k = layout.segments[-1]
    if k != 'video' or b-a != len(region) or b != layout.seq_len:
        raise ValueError("H3 target region count mismatch")
    if len(images)>9 or not images or region[:,len(images):].any().item():
        raise ValueError("Missing or unsupported Picture ordinal")
    return a,b,images


def _picture_plan(rows, region, gain, device, dtype):
    a,b,images=rows
    patterns,inverse=torch.unique(region[:,:len(images)].cpu().bool(),dim=0,return_inverse=True)
    plan=[]
    for i,pattern in enumerate(patterns):
        query=torch.nonzero(inverse==i).flatten()+a
        if not pattern.any():
            query=torch.cat((torch.arange(a),query))
        bias=torch.zeros((1,1,1,b),dtype=dtype,device=device)
        for enabled,(start,stop) in zip(pattern.tolist(),images):
            if enabled:
                bias[...,start:stop]=log(gain)
        plan.append((query.to(device),bias))
    if not any(not p.any() for p in patterns):
        plan.append((torch.arange(a,device=device),torch.zeros((1,1,1,b),dtype=dtype,device=device)))
    return plan


def extend_attention(q,k,v,rows,region,gain,plan=None):
    # Only small CPU oracles may use the math backend.
    a,b,images = rows
    if q.shape != k.shape or q.shape != v.shape or q.ndim != 4 or q.shape[2] != b:
        raise ValueError("Unexpected H3 attention layout")
    d = q.shape[-1]
    pad = ((d+len(images)+7)//8)*8-d
    scale = 1/sqrt(d)
    if not q.is_cuda and b>256:
        raise RuntimeError("Large CPU attention disabled")
    if q.is_cuda:
        from torch.nn.attention import sdpa_kernel, SDPBackend
        from .jit_native_attention import _streaming_attention
        plan=plan if plan is not None else _picture_plan(rows,region,gain,q.device,q.dtype)
        result=torch.empty_like(q)
        for query,bias in plan:
            if not len(query):
                continue
            for head in range(0,q.shape[1],4):
                end=min(head+4,q.shape[1])
                qs=q[:,head:end].index_select(2,query)
                ks,vs=k[:,head:end],v[:,head:end]
                params=torch.backends.cuda.SDPAParams(qs,ks,vs,bias,0.0,False,False)
                if torch.backends.cuda.can_use_cudnn_attention(params):
                    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                        y=F.scaled_dot_product_attention(qs,ks,vs,attn_mask=bias,scale=scale)
                else:
                    y=_streaming_attention(qs,ks,vs,scale=scale,bias=bias)
                result[:,head:end].index_copy_(2,query,y)
        return result.transpose(1,2).flatten(2)
    result = torch.empty_like(q)
    for head in range(0,q.shape[1],4 if q.is_cuda else q.shape[1]):
        end = min(head+(4 if q.is_cuda else q.shape[1]),q.shape[1])
        qx,kx,vx = [F.pad(t[:,head:end],(0,pad)) for t in (q,k,v)]
        qx[...,a:b,d:d+len(images)] = region[:,:len(images)].to(q)*(log(gain)/scale)
        for j,(start,stop) in enumerate(images):
            kx[...,start:stop,d+j] = 1
        y=F.scaled_dot_product_attention(qx,kx,vx,scale=scale)
        result[:,head:end]=y[...,:d]
    return result.transpose(1,2).flatten(2)


def bind(model, region, dims, gain):
    if gain == 1:
        return model
    from comfy.patcher_extension import WrappersMP
    if not 1 < gain <= 2 or not region.any().item():
        raise ValueError("Picture gain requires bound Picture regions and gain > 1")
    clone = model.clone()
    opts = clone.model_options.get("transformer_options",{})
    if opts.get("patches_replace",{}).get("dit") or "optimized_attention_override" in opts:
        raise ValueError("Another attention patch is active. Set Picture gain to 1.")
    if type(clone.model.diffusion_model).__name__ != 'MiniMaxH3Model':
        raise ValueError("Picture gain requires native MiniMax H3")
    count = len(clone.model.diffusion_model.blocks)

    def wrap(executor,x,timestep,context,transformer_options,**kwargs):
        payload = kwargs.get("minimax_payload") or {}
        state = dict(refs=payload.get("refs",[]),seen=set())
        local = dict(transformer_options, sd_jit_live=state)
        y = executor(x,timestep,context,local,**kwargs)
        if len(state['seen']) != count:
            raise RuntimeError("JiT Picture gain was bypassed. Set gain to 1.")
        return y

    def replacement(args, extra):
        options = args['transformer_options']
        if 'optimized_attention_override' in options or options.get('torus'):
            raise RuntimeError("Attention conflict. Set Picture gain to 1.")
        state = options['sd_jit_live']
        if 'rows' not in state:
            state['rows'] = picture_rows(args['layout'],state['refs'],region,dims)
        def override(func,q,k,v,heads,mask=None,**kw):
            if mask is not None or not kw.get('skip_reshape') or kw.get('skip_output_reshape'):
                raise ValueError("Unsupported attention ABI. Set Picture gain to 1.")
            if 'reg' not in state:
                state['reg'] = region.to(q.device)
            if 'plan' not in state:
                state['plan'] = _picture_plan(state['rows'],region,gain,q.device,q.dtype)
            state['seen'].add(options['block_index'])
            return extend_attention(q,k,v,state['rows'],state['reg'],gain,state['plan'])
        local = dict(options,optimized_attention_override=override)
        return extra['original_block'](dict(args,transformer_options=local))

    clone.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL,"sd_jit_picture",wrap)
    for i in range(count):
        clone.set_model_patch_replace(replacement,"dit","double_block",i)
    return clone
