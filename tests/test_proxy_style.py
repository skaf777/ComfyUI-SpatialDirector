import json
import unittest
from unittest.mock import patch
import numpy as np
from scene_fixtures import analyze, box, camera_doc, character, scene, shot, static_camera, storyboard
from spatial_director.projection import CameraPose
from spatial_director.render import (_background, _proxy_edges, _render_buffers, _visual_proxy_layer,
                                     render_frame, render_frames)
from spatial_director.render_context import RenderContext
from spatial_director.previs_cache import ResultCache
import spatial_director.nodes as nodes

class ProxyStyleTests(unittest.TestCase):
    def setUp(self):
        proxy=box('proxy','Rack',(0,0,2),(2.5,2.4,.8),orientation_deg=25)
        proxy['occlusion_geometry']={'mode':'open'}
        self.doc=scene(objects=[proxy],characters=[character('p','Person',(0,0,4))])
        self.cam=camera_doc([shot('s',0,.125,static_camera((0,1.3,-1),(0,1.3,4),50))],.125)
        with patch('spatial_director.projection._prepare_metric',side_effect=lambda s,*args:(s.keyframes,'ok',None)):
            self.analysis,_=analyze(self.doc,self.cam,.125)

    def test_edge_width_includes_internal_face_creases(self):
        mask=np.zeros((80,100),bool);mask[10:70,10:90]=True
        normals=np.zeros((80,100,3),np.float32)
        normals[10:70,10:50,2]=1
        normals[10:70,50:90,0]=1
        for width in (1,4,7):
            edge=_proxy_edges(mask,normals,width)
            self.assertEqual(int(edge[40,40:60].sum()),width)
            self.assertEqual(int(edge[40,10:20].sum()),width)

    def test_faces_edges_do_not_touch_mannequin_or_physical_buffers(self):
        ctx=RenderContext(self.analysis); frame=self.analysis['frames'][0]; pose=CameraPose(frame['position'],frame['target'],frame['fov_y_deg'])
        width,height=640,360; bg=_background(width,height)
        image,depth,ids,normals=_render_buffers(pose,ctx.mesh,width,height,bg)
        baseline=(depth.copy(),ids.copy(),normals.copy())
        proxy=self.analysis['entities'][0]
        isolated,visible,color,proxy_normals=_visual_proxy_layer(pose,proxy,width,height,bg,depth,ids,None)
        person_start,person_end=next((a,b) for e,a,b in ctx.ranges if e.key=='p')
        person_ids=tuple(int(x)+1 for x in np.unique(ctx.mesh.parts[person_start:person_end]))
        persons=np.isin(ids,person_ids)
        visible &= ~persons
        edges=_proxy_edges(isolated,proxy_normals,4) & visible
        faces=visible & ~edges
        self.assertGreater(int(edges.sum()),0); self.assertGreater(int(faces.sum()),0); self.assertGreater(int(persons.sum()),0)
        plain=render_frame(frame,ctx.mesh,width,height,bg)
        styled=render_frame(frame,ctx.mesh,width,height,bg,visual_proxies=((proxy,None),),character_ids=person_ids)
        np.testing.assert_array_equal(styled[persons],plain[persons])
        np.testing.assert_array_equal(styled[edges],np.zeros_like(styled[edges]))
        np.testing.assert_allclose(styled[faces],plain[faces]*.25+color[faces]*.75,atol=1e-6)
        for before,after in zip(baseline,_render_buffers(pose,ctx.mesh,width,height,bg)[1:]): np.testing.assert_array_equal(before,after)
        without_faces=render_frame(frame,ctx.mesh,width,height,bg,visual_proxies=((proxy,None),),character_ids=person_ids,proxy_opacity=0)
        np.testing.assert_allclose(without_faces[faces],plain[faces],atol=1e-6)
        np.testing.assert_array_equal(without_faces[edges],np.zeros_like(without_faces[edges]))

    def test_solid_front_wall_hides_proxy(self):
        wall=box('front','Wall',(0,0,.5),(8,5,.3))
        doc=scene(objects=[wall]+self.doc['geometry']['objects'],characters=self.doc['characters'])
        with patch('spatial_director.projection._prepare_metric',side_effect=lambda s,*args:(s.keyframes,'ok',None)):
            analysis,_=analyze(doc,self.cam,.125)
        frame=analysis['frames'][0];ctx=RenderContext(analysis);pose=CameraPose(frame['position'],frame['target'],frame['fov_y_deg'])
        bg=_background(640,360);_,depth,ids,_=_render_buffers(pose,ctx.mesh,640,360,bg)
        proxy=next(e for e in analysis['entities'] if e.key=='proxy')
        _,visible,_,_=_visual_proxy_layer(pose,proxy,640,360,bg,depth,ids,None)
        self.assertFalse(visible.any())
        plain=render_frame(frame,ctx.mesh,640,360,bg)
        styled=render_frame(frame,ctx.mesh,640,360,bg,visual_proxies=((proxy,None),))
        np.testing.assert_array_equal(plain,styled)

    def test_custom_proxy_and_solid_only_render(self):
        for mode in ('custom','solid'):
            proxy=box('proxy','Rack',(0,0,2),(2.5,2.4,.8),orientation_deg=25)
            proxy['occlusion_geometry']={'mode':mode}
            if mode=='custom':
                proxy['occlusion_geometry']['components']=[{'primitive_type':'box',
                    'center':{'x':-1,'y':0,'z':0},'size':{'x':.2,'y':2.4,'z':.8}}]
            doc=scene(objects=[proxy],characters=self.doc['characters'])
            with patch('spatial_director.projection._prepare_metric',side_effect=lambda s,*args:(s.keyframes,'ok',None)):
                analysis,_=analyze(doc,self.cam,.125)
            transparent=render_frames(analysis,160,90,proxy_opacity=0,proxy_edge_width=1).numpy()
            opaque=render_frames(analysis,160,90,proxy_opacity=100,proxy_edge_width=8).numpy()
            self.assertEqual(np.array_equal(transparent,opaque),mode=='solid')

    def test_node_settings_cache_and_nonvisual_outputs(self):
        old=nodes.PREVIS_RESULT,nodes.PREVIS_BASE,nodes.PREVIS_DESCRIPTION
        nodes.PREVIS_RESULT,nodes.PREVIS_BASE,nodes.PREVIS_DESCRIPTION=(ResultCache() for _ in range(3))
        try:
            schema={x.id:x for x in nodes.SpatialDirectorRender.define_schema().inputs}
            self.assertEqual(schema['proxy_opacity'].default,75);self.assertEqual(schema['proxy_edge_width'].default,4)
            with patch('spatial_director.nodes.render_frames', wraps=nodes.render_frames) as render, patch('spatial_director.nodes.prepare_compiler_input', wraps=nodes.prepare_compiler_input) as prepare:
                args=(storyboard(self.cam),json.dumps(self.doc),.125)
                normal=nodes.SpatialDirectorRender.execute(*args)
                altered=nodes.SpatialDirectorRender.execute(*args,proxy_opacity=20,proxy_edge_width=8)
                repeated=nodes.SpatialDirectorRender.execute(*args,proxy_opacity=20,proxy_edge_width=8)
                self.assertEqual(render.call_count,2);self.assertEqual(prepare.call_count,1);self.assertIs(altered,repeated)
            for i in (0,1,2,3,5,6):self.assertEqual(normal.args[i],altered.args[i])
            self.assertFalse(np.array_equal(normal.args[4].numpy(),altered.args[4].numpy()))
            self.assertNotEqual(ResultCache.key('p','s',1,proxy_opacity=75),ResultCache.key('p','s',1,proxy_opacity=20))
            self.assertNotEqual(ResultCache.key('p','s',1,proxy_edge_width=4),ResultCache.key('p','s',1,proxy_edge_width=8))
        finally:
            nodes.PREVIS_RESULT,nodes.PREVIS_BASE,nodes.PREVIS_DESCRIPTION=old

