import json
import unittest
from unittest.mock import patch
import numpy as np
import torch
from types import SimpleNamespace
from comfy_execution.graph_utils import ExecutionBlocker
from spatial_director import h3_av_geometry as geo, h3_av_route as route
from spatial_director.jit_world_data import invalid_packet, freeze_packet
from spatial_director.jit_h3_node import SpatialDirectorJiTH3Adapter as Node
from test_jit_h3_node import packet

class H3SpatialAVTests(unittest.TestCase):
    def test_owner_maps_and_cut(self):
        a=np.array([[1,0],[0,2]],dtype=np.uint8)
        w=np.array([[7,7],[8,8]],dtype=np.uint8)
        raw=geo.store(a,w)
        np.testing.assert_array_equal(geo.decode(raw,2,2),[[1,7],[8,2]])
        d=packet(22,7).unpack()
        for f in d['frames']: f[geo.FIELD]=geo.store(np.ones((32,32),dtype=np.uint8),np.zeros((32,32),dtype=np.uint8))
        spans=geo.timeline(d)
        self.assertIn(-1,[s for _,s in spans])
        weights,cuts,_,_=geo.regions(d,2,2)
        self.assertFalse(weights.reshape(len(cuts),4,9)[cuts<0].any())
        bad=invalid_packet('x','invalid')
        self.assertIs(geo.attach(bad,[]),bad)

    def test_node_bypass_and_dispatch(self):
        d=packet(5,5).unpack()
        for f in d['frames']: f[geo.FIELD]='x'
        p=freeze_packet(d); video=torch.zeros(5,32,32,3); model=object()
        self.assertEqual(set(Node.check_lazy_status('H3 SPATIAL AV')),{'model','previs_frames'})
        out=Node.execute(p,mode='H3 SPATIAL AV',model=model,previs_frames=video,strength=0)
        self.assertIs(out.args[0],model); self.assertIs(out.args[1],video)
        self.assertIsInstance(out.args[3],ExecutionBlocker); self.assertEqual(out.args[4],5)
        self.assertFalse(json.loads(out.args[2])['first_frames_required'])
        with self.assertRaisesRegex(ValueError,'SAME Render'):
            Node.execute(p,mode='H3 SPATIAL AV',model=model,previs_frames=video[:-1])

    def test_attention_matches_dense(self):
        torch.manual_seed(7); q=torch.randn(1,2,12,8); k=torch.randn_like(q); v=torch.randn_like(q)
        qb=torch.randn(12,3); kb=torch.randn(12,3)
        out=route.routed_attention(q,k,v,(qb,kb,3))
        scores=q@k.transpose(-1,-2)/8**.5 + qb@kb.T
        expected=(scores.softmax(-1)@v).transpose(1,2).flatten(2)
        torch.testing.assert_close(out,expected,rtol=1e-5,atol=1e-5)
        torch.testing.assert_close(route.online(q,k,v,8**-.5,3,4),torch.nn.functional.scaled_dot_product_attention(q,k,v),rtol=1e-5,atol=1e-5)

    def test_native_tokenizer_and_empty_negative(self):
        from comfy.text_encoders.minimax import MiniMaxH3Tokenizer, token_tags_from_embeds_info, VISION_START, VISION_END
        tokenizer=MiniMaxH3Tokenizer.__new__(MiniMaxH3Tokenizer)
        tokenizer.clip='fake'
        tokenizer.fake=SimpleNamespace(tokenize_with_weights=lambda text, **kw: [[(42,1.0)]])
        image=torch.zeros(1,32,32,3)
        items=[{'type':'image','data':image} for _ in range(9)]
        items += [{'type':'video','data':torch.zeros(5,32,32,3)}, {'type':'audio'}]
        entries=tokenizer.tokenize_with_weights('scene',minimax_ref_items=items)['fake'][0]
        positions=[i for i,x in enumerate(entries) if isinstance(x[0],dict)]
        self.assertEqual(len(positions),12)
        self.assertTrue(all(entries[i-1][0]==VISION_START and entries[i+1][0]==VISION_END for i in positions))
        tags=token_tags_from_embeds_info(len(entries),[{'type':'image','index':i,'size':1} for i in positions])
        self.assertTrue(all(tags[i-1:i+2].tolist()==[0,0,0] for i in positions))
        wrapper=route.make_wrapper({},1,1,{1})
        sentinel=object()
        result=wrapper(lambda *a,**kw: sentinel,torch.zeros(1),torch.ones(1),None,{'cond_or_uncond':[1]},minimax_payload={})
        self.assertIs(result,sentinel)

    def test_missing_picture_is_rejected(self):
        from comfy.ldm.minimax.model import PackedLayout
        refs=[{'kind':'image','latent_h':2,'latent_w':2} for _ in range(8)]
        refs.append({'kind':'video','latent_t':2,'latent_h':2,'latent_w':2,'ref_audio_t':0})
        tags=torch.tensor([1,0,1]*9)
        layout=PackedLayout(len(tags),2,2,2,3,refs=refs)
        with self.assertRaisesRegex(ValueError,'nine consecutive Pictures'):
            route.mapping(layout,{'refs':refs,'text_token_tags':tags})

if __name__=='__main__': unittest.main()
