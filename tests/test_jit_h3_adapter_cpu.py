"""Run directly with portable Python, without server, weights or sampler."""
from types import SimpleNamespace as NS
from pathlib import Path
import sys
import json
import unittest
import torch
from torch import nn
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'spatial_director'))
from jit_h3_weights import Block,Session,plan
from jit_h3_regions import extend_attention,picture_rows,bind


class I8(nn.Module):
    """Integer storage fixture, not a custom CUDA quantizer."""
    def __init__(self,a,b):
        super().__init__()
        self.in_features,self.out_features=a,b
        self.register_buffer("weight",torch.randint(-6,7,(b,a),dtype=torch.int8))
    def forward(self,x):
        return F.linear(x,self.weight.to(x)/8)


class Fused(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1=I8(6,20)
        self.fc2=I8(10,6)
        self.fail=False
    def forward(self,x):
        gate,up=self.fc1(x).chunk(2,-1)
        if self.fail:
            raise RuntimeError("interrupted")
        # Intentionally do not invoke fc2.forward
        return F.linear(F.silu(gate)*up,self.fc2.weight.to(x)/8)


def standard():
    att=NS(heads=2,head_dim=4,qkv_proj=I8(6,24),out_proj=I8(8,6))
    mlp=Fused()
    pairs=[(torch.randn(2,a)*.2,torch.randn(b,2)*.2)
           for a,b in [(6,8)]*3+[(8,6),(6,20),(10,6)]]
    return att,mlp,pairs


class Tests(unittest.TestCase):
    def setUp(self):
        self.prev=torch.get_rng_state()
        torch.manual_seed(23)
    def tearDown(self):
        torch.set_rng_state(self.prev)

    @torch.inference_mode()
    def test_scoped_int8_fused(self):
        att,mlp,p=standard()
        x=torch.randn(11,6)
        original=mlp(x)
        before=[m.weight.clone() for m in (att.qkv_proj,att.out_proj,mlp.fc1,mlp.fc2)]
        for strength in [1.,.35,0.]:
            sess=Session([(att,mlp,p)],strength)
            sess.inject(None)
            try:
                def d(i):
                    a,b=p[i]
                    return strength*(b@a)
                expected=F.linear(x,before[0].float()/8+torch.cat([d(i) for i in range(3)]))
                torch.testing.assert_close(att.qkv_proj(x),expected)
                q=expected[:,:8]
                torch.testing.assert_close(att.out_proj(q),F.linear(q,before[1].float()/8+d(3)))
                g,u=F.linear(x,before[2].float()/8+d(4)).chunk(2,-1)
                expected=F.linear(F.silu(g)*u,before[3].float()/8+d(5))
                torch.testing.assert_close(mlp(x),expected)
                mlp.fail=True
                with self.assertRaises(RuntimeError):
                    mlp(x)
                mlp.fail=False
                torch.testing.assert_close(mlp(x),expected)
            finally:
                sess.eject(None)
            self.assertTrue(torch.equal(mlp(x),original))
            for layer,old in zip((att.qkv_proj,att.out_proj,mlp.fc1,mlp.fc2),before):
                self.assertTrue(torch.equal(layer.weight,old))
                self.assertFalse(layer._forward_hooks)

    def test_meta_312(self):
        shapes=json.loads((HERE/'data'/'jit_student_shapes.json').read_text())
        state={k:torch.empty(s,device='meta') for k,s in shapes.items()}
        def lin(a,b):return NS(in_features=a,out_features=b)
        def block():
            return NS(attn=NS(heads=56,head_dim=128,qkv_proj=lin(5376,21504),out_proj=lin(7168,5376)),
                      mlp=NS(fc1=lin(5376,28672),fc2=lin(14336,5376)))
        dit=NS(blocks=[block() for _ in range(50)],token_refiner=NS(blocks=[block(),block()]))
        self.assertEqual(sum(len(x[2]) for x in plan(dit,state)),312)
        state.pop(next(iter(state)))
        with self.assertRaisesRegex(ValueError, 'Missing JiT tensor'):
            plan(dit,state)

    def test_picture_swap(self):
        layout=NS(signature=(1,2,2,4,1),seq_len=13,segments=[(0,1,'text'),(1,2,'ref_img'),
            (2,4,'ref_audio'),(4,6,'ref_img'),(6,7,'ref_img'),(7,9,'audio'),(9,13,'video')])
        im=dict(kind='image',latent_h=2,latent_w=2)
        refs=[im,dict(kind='video_audio',latent_t=2,ref_audio_t=1,latent_h=2,latent_w=2),im]
        r=torch.zeros(4,9,dtype=torch.bool)
        r[0,0]=r[2,1]=r[3,0]=True
        rows=picture_rows(layout,refs,r,(2,32,64))
        self.assertEqual(rows,(9,13,[(1,2),(6,7)]))
        q,k,v=torch.randn(3,1,2,13,8,dtype=torch.float64)
        out=extend_attention(q,k,v,rows,r,1.25)
        scores=q@k.transpose(-1,-2)/8**.5
        from math import log
        scores[...,9,1]+=log(1.25)
        scores[...,11,6]+=log(1.25)
        scores[...,12,1]+=log(1.25)
        ref=(scores.softmax(-1)@v).transpose(1,2).flatten(2)
        torch.testing.assert_close(out,ref)
        r[:,[0,1]]=r[:,[1,0]]
        other=extend_attention(q,k,v,rows,r,1.25)
        self.assertFalse(torch.allclose(other,out))
        torch.testing.assert_close(out[:,:9],other[:,:9])
        self.assertIs(bind(self,None,None,1.),self)
        r[0,2]=True
        with self.assertRaises(ValueError):
            picture_rows(layout,refs,r,(2,32,64))


if __name__=='__main__':
    unittest.main(verbosity=2)
