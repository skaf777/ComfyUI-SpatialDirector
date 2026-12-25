"""Offline smoke test on trusted Comfy source, narrow random weights only.
Usage: python -B check_cpu.py D:/path/to/ComfyUI/comfy/ldm/minimax/model.py
"""
import ast
import sys
from pathlib import Path
from types import SimpleNamespace as NS
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'spatial_director'))
import jit03_bridge as bridge
from jit_native_attention import bridge_kernel

def mini(path):
    # Local test harness only. Load selected definitions from a trusted checkout
    # without starting Comfy, CLI parsers, model management or a server.
    src=Path(path).read_text(encoding='utf-8-sig')
    names=set('MiniMaxH3Model Attention AdalnProj MLP DiTBlock FinalLayer RefinerBlock TokenRefiner _mod_row _mod_scale_shift _mod_gate'.split())
    defs=[n for n in ast.parse(src).body if getattr(n,'name',None) in names]
    if len(defs)!=len(names): raise ValueError('Different model revision, adapt test harness')
    def swiglu(fc,x,kind):
        if kind!='swiglu': raise ValueError(kind)
        a,b=x.chunk(2,-1)
        return fc(F.silu(a)*b)
    def att(q,k,v,heads,**kw):
        return F.scaled_dot_product_attention(q,k,v).transpose(1,2).flatten(2)
    fake=NS(ops=NS(linear_input_act=swiglu),model_management=NS(
        in_training=False,cast_to=lambda t,device:t.to(device)))
    env=dict(torch=torch,nn=nn,comfy=fake,MLP_CHUNK_TOKENS=8192,ComfyAttention=object,
             AttentionTensorContainer=lambda t:t,optimized_attention=att)
    exec(compile(ast.Module(body=defs,type_ignores=[]),str(path),'exec'),env)
    model=env['MiniMaxH3Model'](hidden_size=8,num_layers=2,token_refiner_num_layers=2,
             num_attention_heads=1,attention_head_dim=8,ffn_hidden_size=12,text_dim=12,
             rope_inv_freq_len=1,adaln_curve_grid=1025,time_embed_dim=8,
             dtype=torch.bfloat16,device='cpu',operations=nn)
    model.adaln_t_table.normal_(std=.2)
    model.rope.inv_freq.fill_(1.)
    return model.eval()

def kernel(q,k,v,plan):
    return bridge_kernel(q,k,v,plan)

def cond(i,ids):
    lengths=[3]+[2]*len(ids)
    labels=torch.repeat_interleave(torch.arange(-1,len(ids)),torch.tensor(lengths))
    mask=torch.zeros(1950,len(ids),dtype=torch.bool)
    for col in range(len(ids)): mask[100*col:100*col+600,col]=True
    return dict(block_index=i,track_ids=ids,prompt=torch.randn(len(labels),12),
                text_lengths=lengths,text_token_tags=torch.ones_like(labels),
                text_groups=labels,object_spatial_mask=mask,box_h=30,box_w=52,box_t=5,
                boxes=torch.randn(1950,96),audio=torch.randn(56,32),audio_t=1.)

@torch.inference_mode()
def run(path):
    if not __debug__: raise RuntimeError('Run without -O')
    torch.manual_seed(42)
    torch.set_num_threads(2)
    base=mini(path)
    print('Pruned table vs Comfy, max error',bridge.table_check(base,'cpu'))
    m=bridge.make_scene_model(base,kernel,'cpu')
    assert next(m.parameters()).numel()==0
    z=torch.randn(1,24,5,30,52)
    ff=torch.randn_like(z[:,:,:1])
    empty=z[:,:,:0]
    c=cond(0,['chara','tair'])
    seen=[]
    base.blocks[0].adaln_proj.register_forward_pre_hook(lambda module,args: seen.append(args[0].clone()))
    def one(first=ff,cur=c,t=.1):
        return m(z,torch.tensor(t),cur,empty,[],first,None,r=torch.tensor(1.))
    a=one()
    assert a.shape==z.shape and a.isfinite().all()
    for t in (0.,.1,.25,.5):
        embed=bridge.n.MiniMaxH3ComfyPrunedTimeEmbedder(lambda:base.adaln_t_table)
        e=embed(torch.tensor([1.,.999,1.,t]),dtype=torch.float32)
        r=embed(torch.tensor([1.,.999,1.,1.]),dtype=torch.float32)
        one(t=t)
        torch.testing.assert_close(seen[-1],.75*e+.25*r,rtol=0,atol=0)
    print('PASS 4 times, 1950 target tokens, first-frame input')
    assert torch.equal(a,one()) and not torch.equal(a,one(first=-ff))
    c2=dict(c,prompt=c['prompt'].clone())
    c2['prompt'][3:5]*=-1
    assert not torch.equal(a,one(cur=c2))
    print('PASS replay, sensitivity to first frame and individual label')
    hist=dict(reference_kind='static_scene_blocks',blocks=[
        dict(reference_kind='static_scene_block',group=-1,block=-3+i,latent_t=5,
        latent_h=30,latent_w=52,source_block=i,rows=torch.randn(1950,96)) for i in range(2)])
    b=m(z,.25,cond(3,['tair','irma']),z,[cond(2,['chara','tair'])],ff,None,r=1.,scene_history=hist)
    assert b.shape==z.shape and b.isfinite().all()
    one(cur=cond(0,[]))
    try: one(first=None)
    except ValueError as ex: assert 'first frame' in str(ex)
    else: raise AssertionError('missing first frame accepted')
    print('PASS previous + two historical blocks, changed tracks, no labels, missing first frame rejected')
    if len(sys.argv)>2:
        # Optional trusted local source from kit 03. This script runs alone.
        sys.path.insert(0,str(Path(sys.argv[2]).resolve()))
        import bootstrap
        from recording_dmd import rollout,DMDConfig
        item=dict(target=z,conditions=c,clean_history=empty,clean_history_conditions=[],
                  first_frame=ff,scene_history=None)
        cfg=DMDConfig(denoising_steps=4,shift=3.,noise_probability=0.,saturation_probability=0.)
        def test_roll():
            seen.clear()
            gen=torch.Generator().manual_seed(42)
            pred=rollout(m,item,gen,cfg,exit_index=3)
            assert pred.clean.shape==z.shape and pred.clean.isfinite().all() and len(seen)==4
            assert pred.exit_index==3
            return pred.clean,gen.get_state()
        y,rng=test_roll()
        other,end=test_roll()
        assert torch.equal(y,other) and torch.equal(rng,end)
        print('PASS upstream DMD rollout twice, four calls per run, same clean output and RNG')
    print('CPU smoke only. No INT8, LoRA, Qwen, VAE, CUDA, video or audio generation.')

if __name__=='__main__': run(sys.argv[1])
