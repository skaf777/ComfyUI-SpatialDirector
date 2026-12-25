"""Read real checkpoint on CPU and verify registry via small public API fixtures.
Run directly with portable Python, without server or sampling.
"""
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import torch
from torch import nn
import copy

root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'spatial_director'),str(root.parent.parent)]
import jit_h3_weights as jw
from comfy.cli_args import args
args.cpu=True  # This standalone probe process only.
from comfy.patcher_extension import PatcherInjection
from comfy.ldm.minimax.model import MLP, Attention
import comfy.ops

def mini():
    att=Attention(6,2,4,1e-5,operations=nn)
    mlp=MLP(6,10,operations=nn)
    p=[(torch.randn(2,a)*.1,torch.randn(b,2)*.1)
       for a,b in [(6,8)]*3+[(8,6),(6,20),(10,6)]]
    hook=jw.Session([(att,mlp,p)],.7)
    x=torch.randn(11,6)
    y=mlp(x)
    hook.inject(None)
    try:
        g,u=nn.functional.linear(x,mlp.fc1.weight+.7*p[4][1]@p[4][0]).chunk(2,-1)
        ref=nn.functional.linear(nn.functional.silu(g)*u,mlp.fc2.weight+.7*p[5][1]@p[5][0])
        torch.testing.assert_close(mlp(x),ref)
    finally:
        hook.eject(None)
    torch.testing.assert_close(y,mlp(x),rtol=0,atol=0)
    print("OK local H3 MLP on tiny CPU inputs")

class Fixture:
    def __init__(self,dit):
        self.model=NS(diffusion_model=dit)
        self.injections={}
    def clone(self):
        obj=copy.copy(self)
        obj.injections=self.injections.copy()
        return obj
    def set_injections(self,key,value):
        self.injections[key]=value
    def get_injections(self,key):
        return self.injections[key]


def meta():
    def block():
        return NS(attn=Attention(5376,56,128,1e-5,device='meta',operations=nn),
                  mlp=MLP(5376,14336,device='meta',operations=nn))
    dit=type("MiniMaxH3Model",(),{})()
    dit.blocks=[block() for _ in range(50)]
    dit.token_refiner=NS(blocks=[block(),block()])
    base=Fixture(dit)
    clone=jw.register(base,1.)
    assert not base.injections and len(clone.injections)==1
    inj=next(iter(clone.injections.values()))[0]
    assert isinstance(inj,PatcherInjection)
    inj.inject(clone)
    try:
        assert all(m.mlp._forward_hooks and m.attn.qkv_proj._forward_hooks
                   for m in dit.blocks+dit.token_refiner.blocks)
    finally:
        inj.eject(clone)
    assert not dit.blocks[0].mlp._forward_hooks
    print("OK real JiT student on local H3 meta layers with a fixture patcher, not the INT8 checkpoint")

if __name__=="__main__":
    with torch.inference_mode():
        mini()
        meta()
