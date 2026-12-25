"""Experimental native H3 Ref2VA placement. One AV sampler, no new model or keyframe."""
from __future__ import annotations
import logging
import math
import json
import torch
import torch.nn.functional as F
from .h3_av_geometry import FIELD,require,regions,timeline,families

MODE="H3 SPATIAL AV"
LOG=logging.getLogger('SpatialDirector.H3AV')
def mapping(layout,payload):
    # Comfy MiniMax-H3 token order: Pictures, videos (+optional audio), separate audio.
    L,T,H,W,_=layout.signature
    require(H%2==W%2==0 and not payload.get('keyframes'),'Use Ref2VA without keyframe guides')
    tags=payload.get('text_token_tags')
    require(torch.is_tensor(tags) and tags.numel()==L,'Need minimax_token_tags from native CLIP')
    tags=tags.detach().reshape(-1).cpu()
    require(bool(((tags==0)|(tags==1)).all()),'Unexpected text modality tags')
    flip=F.pad((tags==0).to(torch.int8),(1,1)).diff()
    vision=list(zip((flip==1).nonzero().flatten().tolist(),(flip==-1).nonzero().flatten().tolist()))
    packed=[(a,b,k) for a,b,k in layout.segments if k in ('ref_img','ref_audio')]
    def take(kind,n):
        require(bool(packed),'Missing reference span')
        a,b,k=packed.pop(0)
        require(k==kind and b-a==n and 0<=a<b<=layout.seq_len,'Reference span mismatch')
        return (a,b)
    pics=[]; video=None; phase=0
    for ref in payload.get('refs',[]):
        k=ref['kind']
        require(k in ('image','video','video_audio','audio'),'Unknown reference type')
        at=int(ref.get('ref_audio_t',0))
        if at: take('ref_audio',2*at)
        if k=='audio':
            phase=2
            continue
        gh,gw=int(ref['latent_h'])//2,int(ref['latent_w'])//2
        if k=='image':
            require(phase==0,'Unexpected reference order')
            pics.append(take('ref_img',gh*gw))
        else:
            require(phase<2 and video is None,'This mode takes a single previs as Video 1')
            phase=1
            require(int(ref['latent_t'])==T,'Video 1 must cover the entire aligned take')
            video=(*take('ref_img',T*gh*gw),gh,gw)
    require(not packed and len(pics)==9 and video is not None,'Connect all nine consecutive Pictures and one aligned Video 1')
    # 2 Hz sample, pad odd count, consecutive pairs. 17n+5 frames = 5n+2 latents.
    require(T%5==2,'Unexpected H3 video length')
    n=(T//5)*17+5
    require(len(vision)==len(pics)+(n+23)//24,'Qwen picture/video group count mismatch. Disable token pruning.')
    a,b,k=layout.segments[-1]
    require(k=='video' and b==layout.seq_len and b-a==T*(H//2)*(W//2),'Invalid H3 target rows')
    return pics,video,vision,a

def xyz(T,h,w):
    # Normalized image coordinates, then time. H3 patchify is time-major, X fastest.
    t,y,x=torch.meshgrid(*[(torch.arange(n,dtype=torch.float32)+.5)/n for n in (T,h,w)],indexing='ij')
    return torch.stack((x,y,t),-1).reshape(-1,3)

def build(layout,payload,doc,geo,strength,gain,progress):
    pics,video,vision,start=mapping(layout,payload)
    L,T,H,W,A=layout.signature
    weight,shots,kinds,present=geo
    require(len(shots)==T and weight.shape==((H//2)*(W//2)*T,9),'H3 target differs from Render')
    require(all(p<=len(pics) for p in kinds),'A bound native Picture is missing. Do not leave gaps before the last Picture.')
    N=layout.seq_len; H//=2; W//=2
    require(abs((W/H)/(doc['width']/doc['height'])-1)<.08,'Match Render and H3 aspect ratios')
    va,vb,rh,rw=video
    require(abs((rw/rh)/(doc['width']/doc['height'])-1)<.08,'Video 1 crop differs from Render')
    cut=shots.repeat_interleave(H*W)
    vcut=shots.repeat_interleave(rh*rw)
    ns=1+int(shots.max())
    require(ns<=64,'Too many shots in one H3 take')
    # For query i and key j, extra logit is dot(Qb[i], Kb[j]).
    # 9 picture columns, Video1 VAE, Qwen video, 3 coords + norm, optional shot columns.
    rank=15+(ns if ns>1 else 0)
    qb=torch.zeros((N,rank),dtype=torch.float32)
    kb=torch.zeros_like(qb)
    q=qb[start:]
    valid=(cut>=0).float()
    actors=[i-1 for i,k in kinds.items() if k=='character']
    strength=float(strength)
    for p,kind in kinds.items():
        w=weight[:,p-1]
        if kind=='character':
            other=(weight[:,actors].sum(1)-w).clamp(0,1)
            # At mixed boundaries leave the association neutral. Soften outside suppression
            # to allow hair/costumes to extend beyond the mannequin silhouette.
            delta=(2.0*gain*w-1.05*(1-w)-1.0*other)
        else:
            delta=(1.15*gain*w-.55*(1-w))
        q[:,p-1]=valid*delta
        for a,b in (pics[p-1],vision[p-1]):
            kb[a:b,p-1]=1.
    # Last half of denoising: lower the draft's visual influence, both paths.
    # Positive alignment at the start, spatial/temporal distance penalty for video only.
    f=min(1.,max(0.,(progress-.18)/.68)); f=f*f*(3-2*f)
    target=xyz(T,H,W); source=xyz(T,rh,rw)
    coeff=torch.tensor([1.7,1.7,2.4])*(1.-.6*f)
    q[:,9]=(.38-2.55*f)-(target.square()*coeff).sum(1)
    q[:,10]=-.20-1.85*f
    q[:,11:14]=2*target*coeff
    q[:,14]=-1
    kb[va:vb,9]=1.
    kb[va:vb,11:14]=source
    kb[va:vb,14]=(source.square()*coeff).sum(1)
    for a,b in vision[len(pics):]:kb[a:b,10]=1.
    if ns>1:
        for i in range(ns):
            q[:,15+i]=-2.6*((cut>=0)&(cut!=i)).float()
            kb[va:vb,15+i]=(vcut==i).float()
    # Do not impose either shot's location on the shared cell.
    q[cut<0]=0
    qb.mul_(strength)
    return qb,kb,start

def online(q,k,v,scale,qchunk=256,kchunk=1024):
    # Exact streaming softmax, FP32 accumulator. For platforms without fused SDPA.
    out=torch.empty_like(q)
    for i in range(0,q.shape[2],qchunk):
        x=q[:,:,i:i+qchunk].float()
        acc=torch.zeros_like(x)
        mx=torch.full((*x.shape[:-1],1),-torch.inf,device=x.device,dtype=x.dtype)
        den=torch.zeros_like(mx)
        for j in range(0,k.shape[2],kchunk):
            block=k[:,:,j:j+kchunk].float()
            scores=(x@block.transpose(-2,-1)).mul_(scale)
            m=torch.maximum(mx,scores.amax(-1,keepdim=True))
            keep=(mx-m).exp_()
            scores.sub_(m).exp_()
            acc.mul_(keep).add_(scores@v[:,:,j:j+kchunk].float())
            den.mul_(keep).add_(scores.sum(-1,keepdim=True))
            mx=m
        out[:,:,i:i+qchunk]=(acc/den).to(q.dtype)
    return out

def routed_attention(q,k,v,factors,head_batch=4,backend=None):
    require(q.shape==k.shape==v.shape and q.ndim==4 and q.shape[0]==1,'Unexpected QKV')
    qb,kb,start=factors
    _,heads,n,d=q.shape
    require(qb.shape==kb.shape and len(qb)==n and 0<start<n,'Routing factors mismatch')
    # Logit scale MUST remain 1/sqrt(original d). Explicit zeros in V.
    pad=((d+qb.shape[1]+7)//8)*8-d
    extra_q=(qb*math.sqrt(d)).to(q)
    extra_k=kb.to(k)
    output=torch.empty((1,n,heads,d),device=q.device,dtype=q.dtype)
    if backend is None:backend={}
    for i in range(0,heads,head_batch):
        j=min(heads,i+head_batch)
        def pack(x,extra=None):
            p=F.pad(x[:,i:j],(0,pad))
            if extra is not None:p[...,d:d+extra.shape[1]]=extra
            return p
        a,b,c=pack(q,extra_q),pack(k,extra_k),pack(v)
        y=None
        if q.is_cuda and backend.get('name')!='stream':
            from torch.nn.attention import sdpa_kernel,SDPBackend
            try:
                with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION,SDPBackend.FLASH_ATTENTION]):
                    y=F.scaled_dot_product_attention(a,b,c,scale=d**-.5)
                backend['name']='fused'
            except torch.cuda.OutOfMemoryError:
                raise
            except RuntimeError as err:
                if not any(w in str(err).lower() for w in ('no available kernel','no viable backend','not compiled','not supported','no kernel found')): raise
                LOG.warning('H3 spatial routing switching to bounded attention. Expect slower sampling.')
                backend['name']='stream'
        if y is None:
            if not q.is_cuda and n<=2048 and backend.get('name')!='stream':
                y=F.scaled_dot_product_attention(a,b,c,scale=d**-.5)
            else:
                y=online(a,b,c,d**-.5)
        output[:,:,i:j]=y[...,:d].transpose(1,2)
        del a,b,c,y
    return output.flatten(2)

def progress_of(timestep,opts):
    sigma=float(timestep.flatten()[0])/1000.
    grid=opts.get('sample_sigmas')
    if torch.is_tensor(grid) and grid.ndim==1 and len(grid)>=3:
        return min(1.,int((grid-sigma).abs().argmin())/max(1,len(grid)-2))
    shift=float(opts.get('minimax_h3_sigma_shift_video',12.))
    return 1.-sigma/(shift+sigma*(1.-shift))

def make_wrapper(doc,strength,gain,indices):
    cache={}
    def wrapper(executor,x,timestep,context,transformer_options,**kwargs):
        payload=kwargs.get('minimax_payload') or {}
        # A genuinely unconditioned CFG branch has no refs.
        if not payload.get('refs') and transformer_options.get('cond_or_uncond')==[1]:
            return executor(x,timestep,context,transformer_options,**kwargs)
        require(not transformer_options.get('optimized_attention_override') and not transformer_options.get('seamless_tiling'),
                'Conflicting attention override or tiling')
        seen=set(); local={}
        progress=progress_of(timestep,transformer_options)
        def override(func,q,k,v,heads,mask=None,**kw):
            opts=kw.get('transformer_options',{})
            layout=opts.get('minimax_h3_layout')
            layer=opts.get('block_index')
            if layout is None or layer not in indices or q.ndim!=4 or q.shape[2]!=layout.seq_len:
                return func(q,k,v,heads,mask=mask,**kw)
            require(mask is None and kw.get('skip_reshape') and not kw.get('skip_output_reshape'),
                    'Unexpected MiniMax attention ABI')
            if 'factors' not in local:
                _,T,H,W,_=layout.signature
                key=(T,H,W)
                if key not in cache:
                    cache[key]=regions(doc,H//2,W//2)
                    weights,cuts,kinds,_=cache[key]
                    LOG.info('SD H3 spatial: target %s, cuts %s, bound rows P1..9 %s',key,
                             torch.where(cuts<0)[0].tolist(),(weights>0).sum(0).tolist())
                qb,kb,offset=build(layout,payload,doc,cache[key],strength,gain,progress)
                local['factors']=(qb.to(q),kb.to(q),offset)
            seen.add(layer)
            return routed_attention(q,k,v,local['factors'],backend=cache.setdefault('backend',{}))
        options=dict(transformer_options,optimized_attention_override=override)
        y=executor(x,timestep,context,options,**kwargs)
        require(seen==indices,'H3 routing bypassed. Disable sparse attention, block replacement or feature forecast.')
        return y
    return wrapper

def bind(model,doc,strength,gain):
    if strength==0:return model
    from comfy.patcher_extension import WrappersMP
    require(0<strength<=1 and 1<=gain<=2,'Strength 0..1, picture_gain 1..2')
    opts=model.model_options.get('transformer_options',{})
    require(not opts.get('patches_replace',{}).get('dit') and not opts.get('optimized_attention_override'),
            'Use clean Stage 1. Disable other reference, sparse or block replacement patches.')
    base=model.model.diffusion_model
    require(type(base).__name__=='MiniMaxH3Model' and len(base.blocks)==50,'Expected native H3 Stage 1, 50 blocks')
    require(not model.model_options.get('sd_av05'),'Already attached')
    clone=model.clone()
    # Apply on alternating layers to limit compute. Text refiner is never patched.
    clone.model_options['sd_av05']=True
    clone.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL,'sd_av05',
                               make_wrapper(doc,strength,gain,set(range(1,50,2))))
    return clone

def node_output(io,packet,model,previs,strength,gain,outputs=5):
    require(model is not None and torch.is_tensor(previs),'Connect Stage 1 MODEL and PREVIS_FRAMES [4]')
    doc=packet.unpack()
    require(doc.get('status')=='ready','Invalid Render data')
    spans=timeline(doc); kinds=families(doc)
    n=doc['authored_count']; m=doc['h3_aligned_count']
    require(previs.shape==(m,doc['height'],doc['width'],3),'Connect PREVIS_FRAMES from the SAME Render')
    require(all(FIELD in f for f in doc['frames']),'Refresh patched Render and its cache')
    patch=bind(model,doc,strength,gain)
    info=json.dumps(dict(mode=MODE,authored=n,aligned=m,bindings=kinds,
        shots=1+doc['frames'][-1]['shot_index'],mixed_cells=[i for i,(_,s) in enumerate(spans) if s<0],
        strength=strength,gain=gain,first_frames_required=False,student=False,visual_verification=False))
    result=[patch,previs,info]
    if outputs==5:
        from comfy_execution.graph_utils import ExecutionBlocker
        result.extend([ExecutionBlocker(None),n])
    return io.NodeOutput(*result,ui={'sd_jit':[{'status':MODE+' • '+str(n)+' frames'}]})
