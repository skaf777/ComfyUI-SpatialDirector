"""One real model call on artificial conditioning. No Comfy imports or model loading.
Invoke inside the local loaded model / student context with computed kernel adapter.
"""
from time import perf_counter
import torch
from . import make_scene_model, table_check, TIME_BACKEND

def probe(dit, kernel, device, *, seed=42, before_block=None):
    device=torch.device(device)
    if device.type!='cuda': raise ValueError('Use this probe on the selected RTX only')
    if device.index is None: device=torch.device('cuda',torch.cuda.current_device())
    if len(dit.blocks)!=50 or len(dit.token_refiner.blocks)!=2:
        raise ValueError('Expected 50+2 blocks')
    width=int(dit.condition_proj.in_features)
    if width==dit.hidden_size: raise ValueError('Verify raw Qwen width')
    scene=make_scene_model(dit,kernel,device,before_block=before_block)
    g=torch.Generator(device='cpu').manual_seed(seed)
    def rand(*shape): return torch.randn(*shape,generator=g)
    z=rand(1,24,5,30,52).to(device)
    frame=rand(1,24,1,30,52).to(device)
    regions=torch.zeros(1950,2,dtype=torch.bool)
    regions[:1000,0]=True
    regions[800:1700,1]=True
    c=dict(block_index=0,track_ids=['A','B'],prompt=rand(12,width),
           text_lengths=[8,2,2],text_token_tags=torch.tensor([1,1,0,0,0,0,1,1,1,1,1,1]),
           text_groups=torch.tensor([-1]*8+[0,0,1,1]),object_spatial_mask=regions,
           box_h=30,box_w=52,box_t=5,boxes=rand(1950,96),audio=rand(56,32),audio_t=1.)
    seen=[]
    def hook(kind,index):
        def collect(*args): seen.append((kind,index))
        return collect
    handles=[]
    error=table_check(dit,device)
    try:
        for name,blocks in [('refiner',dit.token_refiner.blocks),('main',dit.blocks)]:
            for i,b in enumerate(blocks):
                handles.append(b.register_forward_hook(hook(name,i)))
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started=perf_counter()
        out=scene(z,torch.tensor(.1,device=device),c,z[:,:,:0],[],frame,None,
                  r=torch.tensor(1.,device=device))
        torch.cuda.synchronize(device)
        elapsed=perf_counter()-started
        if seen!=[('refiner',0),('refiner',1)]*3+[('main',i) for i in range(50)]:
            raise RuntimeError(f'Unexpected execution order {seen}')
        info=dict(backend=TIME_BACKEND,gpu=torch.cuda.get_device_name(device),
                  table_error=error,synthetic_conditions=True,generated_video=False,
                  main_calls=50,refiner_calls=6,seconds=elapsed,
                  peak_allocated=torch.cuda.max_memory_allocated(device),
                  peak_reserved=torch.cuda.max_memory_reserved(device),
                  shape=list(out.shape),rms=out.square().mean().sqrt().item())
        return out.cpu(),info
    finally:
        for handle in handles: handle.remove()
