import copy
import unittest
import torch
from unittest.mock import patch
from spatial_director.jit_world_data import freeze_packet
from spatial_director.jit_h3_node import SpatialDirectorJiTH3Adapter as Node, prepare
from comfy_execution.graph_utils import ExecutionBlocker


def packet(count=51, cut=12):
    tracks = [dict(track_id=k, source_id=k, kind='character', label=k, description='',
                   picture_index=i+1, present=True, position=[0,0,1], size=[1,2,1],
                   right=[1,0,0], forward=[0,0,1], visibility='surface') for i,k in enumerate(('a','b'))]
    frames=[]
    for i in range(count):
        visible=[] if i==4 else [dict(track_id='a',box_px=[2,2,12,16],pixels=140,source='surface'),
                                 dict(track_id='b',box_px=[16,2,30,16],pixels=196,source='surface')]
        frames.append(dict(frame_index=i,time_s=i/24,shot_id='one' if i<cut else 'two',
                           shot_index=int(i>=cut), position=[0,1,0],target=[0,1,1],fov_y_deg=50,
                           calibration=dict(fov_tangent_scale=1.,barrel_distortion=0.),
                           character_poses=[],visible=visible,not_visible=[] if visible else ['a','b']))
    return freeze_packet(dict(schema='spatialdirector.jit_world_data/1',status='ready',source_key='test',
        width=32,height=32,authored_count=count,h3_aligned_count=max(5,count)+(5-max(5,count))%17,
        fps=24,coordinate_system='test',warnings=[],diagnostics=[],tracks=tracks,frames=frames))

class NodeTests(unittest.TestCase):
    def test_schema(self):
        schema = Node.define_schema()
        schema.validate()
        self.assertEqual([o.id for o in schema.outputs], ['model', 'jit_video', 'report', 'jit_direct', 'authored_frames'])

    def test_native_routing(self):
        p=packet(3,3); model=object()
        raw=torch.rand(3,480,832,3); padded=torch.cat((raw,raw[-1:].expand(2,-1,-1,-1)))
        with patch('spatial_director.jit_native_pipeline.generate',return_value=(raw,padded,{'backend':'test','reference_mode':'stock'})):
            direct=Node.execute(p,mode='TENCENT DIRECT',model=model,jit_prompt='scene',first_frames=raw[:1])
            self.assertIsInstance(direct.args[0],ExecutionBlocker)
            self.assertIs(direct.args[3],raw)
            self.assertEqual(direct.args[4],3)
            av=Node.execute(p,mode='TENCENT H3 AV',model=model,jit_prompt='scene',first_frames=raw[:1])
            self.assertIs(av.args[0],model)
            self.assertIs(av.args[1],padded)
            self.assertIs(av.args[3],raw)

    def test_preview_off_and_on_zero(self):
        p=packet(); model=object(); original=torch.rand(3,8,8,3)
        off=Node.execute(None, mode='OFF', model=model, original_video=original)
        self.assertIs(off.args[0],model); self.assertIs(off.args[1],original)
        self.assertEqual(Node.check_lazy_status('PREVIEW'),[])
        self.assertEqual(Node.check_lazy_status('OFF'),['model','original_video'])
        self.assertEqual(Node.check_lazy_status('TENCENT DIRECT',model=model),[])
        self.assertEqual(Node.check_lazy_status('TENCENT DIRECT',model=model,clip=None),['clip'])
        prev=Node.execute(p,mode='PREVIEW',width=32,height=32)
        self.assertIsInstance(prev.args[0],ExecutionBlocker)
        self.assertIsInstance(prev.args[1],ExecutionBlocker)
        on=Node.execute(p,mode='ON',model=model,strength=0,picture_gain=1,width=32,height=32,length=53)
        self.assertIs(on.args[0],model); video=on.args[1]
        self.assertEqual(tuple(video.shape),(56,32,32,3))
        self.assertEqual(int(torch.count_nonzero(video[4])),0)
        self.assertGreater(int(torch.count_nonzero(video[5])),0)
        self.assertTrue(torch.equal(video[50],video[55]))
        self.assertEqual(on.ui['sd_jit'][0]['total'],56)
        with self.assertRaisesRegex(ValueError,'normalizes'):
            Node.execute(p,mode='ON',model=model,strength=0,width=32,height=32,length=57)

    def test_cuts_and_picture_swap(self):
        p=packet(); d=p.unpack()
        _,r,v=prepare(d,32,32,0,preview=True)
        self.assertIn(9,v['cuts'])
        self.assertFalse(r[3].any())
        d=copy.deepcopy(d); d['tracks'][0]['picture_index'],d['tracks'][1]['picture_index']=2,1
        _,other,w=prepare(d,32,32,0,preview=True)
        self.assertEqual(v['rows'][0]['png'],w['rows'][0]['png'])
        self.assertTrue(torch.equal(r[:,0],other[:,1]))
        self.assertTrue(torch.equal(r[:,1],other[:,0]))

    def test_long_timeline(self):
        _,r,v=prepare(packet(240).unpack(),32,32,0,preview=True)
        self.assertEqual((v['total'],r.shape[0]),(243,72))

if __name__=='__main__': unittest.main()
