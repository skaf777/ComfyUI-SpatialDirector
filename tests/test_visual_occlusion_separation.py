import json
import unittest
from unittest.mock import patch
import numpy as np
from scene_fixtures import analyze, box, camera_doc, character, scene, shot, static_camera
from spatial_director.compiler import compiler_input
from spatial_director.peripheral_context import peripheral_context
from spatial_director.projection import CameraPose
from spatial_director.render import _background, _render_buffers, render_frames
from spatial_director.render_context import RenderContext
from spatial_director.rendered_composition import rendered_shot_composition
from spatial_director.shot_description import shot_composition_description

class ObjectVisibilityVsOcclusion(unittest.TestCase):
    def make(self, mode, front=False):
        obj=box('rack','Open instrument rack',(0,0,2),(3,3,.4))
        obj['occlusion_geometry']={'mode':mode}
        if mode=='custom':
            obj['occlusion_geometry']['components']=[
                {'primitive_type':'box','center':{'x':x,'y':0,'z':0},'size':{'x':.25,'y':3,'z':.4}}
                for x in (-1.25,1.25)]
        blockers=[box('front','Front wall',(0,0,1),(8,5,.3))] if front else []
        doc=scene(objects=blockers+[obj],characters=[character('p','Person',(0,0,4),picture='<Picture 1>')])
        cam=camera_doc([shot('s',0,1/24,static_camera((0,1.3,-1),(0,1.3,4),50))],1/24)
        with patch('spatial_director.projection._prepare_metric',side_effect=lambda s,*args:(s.keyframes,'ok',None)):
            return analyze(doc,cam,1/24)
    def section(self,text,name):
        return text.split('['+name+']\n\n',1)[1].split('\n\n[/'+name+']',1)[0]

    def test_modes_report_visual_presence_and_correct_occlusion(self):
        for mode in ('solid','open','custom'):
            with self.subTest(mode=mode):
                analysis,prompt=self.make(mode)
                ctx=RenderContext(analysis)
                frame=analysis['frames'][0]
                state=ctx.composition_state(frame)
                self.assertTrue(state['rack'].get('camera_visible',state['rack']['raster_visible']))
                self.assertEqual(state['p']['status'],'fully_occluded' if mode=='solid' else 'visible')
                if mode!='solid':
                    self.assertIn('approximate bounds proxy',state['rack']['visibility_basis'])
                composition=rendered_shot_composition(analysis,report_object_occlusion=True)
                self.assertIn('Open instrument rack',composition.split('NOT VISIBLE:')[0])
                if mode!='solid': self.assertIn('visibility=approximate bounds proxy',composition)
                narrative=shot_composition_description(analysis,report_object_occlusion=True)
                self.assertIn('Open instrument rack',narrative.split('CAMERA-RELATIVE ORIENTATION:')[0])
                if mode!='solid': self.assertIn('visibility is approximate',narrative)
                per=peripheral_context(analysis,RenderContext(analysis))
                item=per['shots'][0]['initial']['entities']['rack']
                self.assertEqual(item['category'],'VISIBLE')
                if mode!='solid': self.assertIn('approximate bounds proxy',item['visibility_basis'])
                text=compiler_input(prompt,analysis,report_object_occlusion=True,peripheral_vision=True)
                self.assertEqual(json.loads(self.section(text,'PERIPHERAL SPATIAL CONTEXT'))['shots'][0]['initial']['entities']['rack']['category'],'VISIBLE')
                projection=json.loads(self.section(text,'SCENE PROJECTION JSON'))
                entry=next(e for e in projection['shots'][0]['objects'] if e['id']=='rack')
                if mode!='solid': self.assertIn('approximate',entry['visual_visibility_basis'])

    def test_open_and_custom_hidden_by_solid_wall(self):
        for mode in ('open','custom'):
            analysis,_=self.make(mode,front=True)
            for report in (False, True):
                context=RenderContext(analysis)
                context.report_object_occlusion=report
                state=context.composition_state(analysis['frames'][0])['rack']
                self.assertFalse(state['camera_visible'])
                self.assertEqual(state['status'],'fully_occluded')
                if report:
                    self.assertIn('front',state['occluders'])
            per=peripheral_context(analysis,RenderContext(analysis))
            item=per['shots'][0]['initial']['entities']['rack']
            self.assertEqual(item['category'],'OFFSCREEN')
            self.assertEqual(item['reason'],'occluded')

    def test_open_proxy_drawn_but_id_depth_unchanged(self):
        analysis,_=self.make('open')
        frame=analysis['frames'][0]
        context=RenderContext(analysis)
        pose=CameraPose(frame['position'],frame['target'],frame['fov_y_deg'])
        _,_,ids,_=_render_buffers(pose,context.full,640,360,context.background)
        self.assertFalse((ids==1).any())
        self.assertTrue((ids==2).any())
        with_proxy=render_frames(analysis,160,90).numpy()
        from spatial_director.render import render_frame
        bg=_background(160,90)
        plain=render_frame(frame,context.mesh,160,90,bg)
        _,_,small_ids,_=_render_buffers(pose,context.mesh,160,90,bg)
        person_start, person_end = next((start,end) for entity,start,end in context.ranges if entity.key=='p')
        person_ids = np.unique(context.mesh.parts[person_start:person_end]) + 1
        person_mask = np.isin(small_ids,person_ids)
        self.assertTrue(person_mask.any())
        np.testing.assert_array_equal(with_proxy[0][person_mask],plain[person_mask])
        self.assertGreater(np.count_nonzero(with_proxy[0]!=plain),0)
        self.assertTrue((ids==2).any(), 'proxy must not write an opaque character blocker')
