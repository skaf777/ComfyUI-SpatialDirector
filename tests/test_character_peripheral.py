import json
import unittest
from unittest.mock import patch
from scene_fixtures import analyze, box, camera_doc, character, keyframe, scene, shot, static_camera
from spatial_director.compiler import compiler_input
from spatial_director.peripheral_context import peripheral_context, _apply_patch
from spatial_director.render import character_colors
from spatial_director.render_context import RenderContext

class CharacterPeripheralTests(unittest.TestCase):
    def analyze(self, doc, cam, duration=.25):
        with patch('spatial_director.projection._prepare_metric', side_effect=lambda s,*args:(s.keyframes,'ok',None)):
            return analyze(doc, cam, duration)

    def camera(self, duration=.25):
        return camera_doc([shot('s',0,duration,static_camera((0,1.3,0),(0,1.3,4),40))],duration)

    def test_visible_peripheral_outside_and_color(self):
        doc=scene(characters=[character('in','Inside',(0,0,4),picture='<Picture 1>'),
                              character('side','Side',(-4.5,0,4),picture='<Picture 7>'),
                              character('far','Far',(-20,0,4)),character('behind','Behind',(0,0,-4)),
                              character('absent','Absent',(0,0,3),present=False)])
        analysis,_=self.analyze(doc,self.camera())
        data=peripheral_context(analysis,RenderContext(analysis),30,20)
        state=data['shots'][0]['initial']['characters']
        self.assertEqual({k:v['category'] for k,v in state.items()},
                         {'in':'VISIBLE','side':'PERIPHERAL','far':'OUTSIDE','behind':'OUTSIDE','absent':'OUTSIDE'})
        self.assertEqual(data['characters']['side']['picture'],'<Picture 7>')
        color,rgb=character_colors(analysis['entities'])['side']
        self.assertEqual(data['characters']['side']['color_name'],color)
        self.assertEqual(data['characters']['side']['rgb'],list(rgb))
        self.assertEqual(data['characters']['side']['take_status'],'PERIPHERAL')
        self.assertIn('position',data['characters']['far'])
        self.assertEqual(state['absent']['reason'],'not_present_in_take')

    def test_occlusion_geometry_real_and_virtual(self):
        for side in (False, True):
            position=(-4.5,0,4) if side else (0,0,4)
            obstacle=box('blocker','Blocker',(-2.25 if side else 0,0,2),(2,3,.4))
            for mode in ('solid','open','custom'):
                obstacle['occlusion_geometry']={'mode':mode}
                if mode=='custom':
                    obstacle['occlusion_geometry']['components']=[{'primitive_type':'box','center':{'x':0,'y':0,'z':0},'size':{'x':2,'y':3,'z':.4}}]
                doc=scene(objects=[obstacle],characters=[character('person','Person',position)])
                analysis,_=self.analyze(doc,self.camera())
                result=peripheral_context(analysis,RenderContext(analysis),30,20)
                state=result['shots'][0]['initial']['characters']['person']
                expected=('PERIPHERAL' if side else 'VISIBLE') if mode=='open' else 'OCCLUDED'
                self.assertEqual(state['category'],expected,(side,mode,state))
                self.assertEqual(result['characters']['person']['take_status'],expected)

    def test_partial_occlusion_is_visible(self):
        obstacle=box('table','Table',(0,0,2),(2,.75,.4))
        analysis,_=self.analyze(scene(objects=[obstacle],characters=[character('p','Person',(0,0,4))]),self.camera())
        state=peripheral_context(analysis,RenderContext(analysis),30,20)['shots'][0]['initial']['characters']['p']
        self.assertEqual(state['category'],'VISIBLE')

    def test_disabled_has_real_states_and_no_peripheral(self):
        doc=scene(characters=[character('p','Person',(-4.5,0,4),picture='<Picture 1>')])
        analysis,prompt=self.analyze(doc,self.camera())
        text=compiler_input(prompt,analysis,peripheral_vision=False,peripheral_horizontal=90,peripheral_vertical=90)
        self.assertNotIn('[PERIPHERAL SPATIAL CONTEXT]',text)
        content=text.split('[CHARACTER VISIBILITY]\n\n')[1].split('\n\n[/CHARACTER VISIBILITY]')[0]
        data=json.loads(content)
        self.assertEqual(data['shots'][0]['initial']['characters']['p']['category'],'OUTSIDE')
        self.assertEqual(data['characters']['p']['take_status'],'OUTSIDE')
        self.assertEqual(data['characters']['p']['picture'],'<Picture 1>')

    def test_camera_movement_changes_and_take_priority(self):
        doc=scene(characters=[character('p','Person',(-4.5,0,4))])
        cam=camera_doc([shot('s',0,.5,[keyframe(0,(0,1.3,0),(0,1.3,4),40),
                                        keyframe(.5,(-3.2,1.3,0),(-3.2,1.3,4),40)])],.5)
        analysis,_=self.analyze(doc,cam,.5)
        data=peripheral_context(analysis,RenderContext(analysis),30,20)
        s=data['shots'][0]; state=s['initial']['characters']['p'].copy(); seen=[state['category']]
        for change in s['changes']:
            if 'p' in change.get('characters',{}):
                _apply_patch(state,change['characters']['p']);seen.append(state['category'])
        self.assertEqual(seen[0],'PERIPHERAL'); self.assertIn('VISIBLE',seen)
        self.assertEqual(data['characters']['p']['take_status'],'VISIBLE')
        self.assertIn('PERIPHERAL',data['characters']['p']['observed_states'])

    def test_character_turn_and_movement_are_recorded(self):
        doc=scene(characters=[character('p','Person',(-4.5,0,4))])
        cam=self.camera(duration=1)
        cam['character_actions']=[{'char_id':'p','action':'move_to','position_m':[-4.0,4], 'start_s':0,'end_s':1}]
        analysis,_=self.analyze(doc,cam,1)
        self.assertEqual(analysis['character_motion'][0]['status'],'completed')
        data=peripheral_context(analysis,RenderContext(analysis),30,20)
        changes=data['shots'][0]['changes']
        self.assertTrue(any('world_center_m' in change.get('characters',{}).get('p',{}) for change in changes))
        self.assertTrue(any('world_forward' in change.get('characters',{}).get('p',{}) for change in changes))
        self.assertIn('PERIPHERAL',data['characters']['p']['observed_states'])

    def test_take_status_across_multiple_shots(self):
        doc=scene(characters=[character('p','Person',(-4.5,0,4))])
        cam=camera_doc([shot('first',0,.125,static_camera((0,1.3,0),(0,1.3,4),40)),
                        shot('second',.125,.25,[keyframe(.125,(-3,1.3,0),(-3,1.3,4),40)])],.25)
        analysis,_=self.analyze(doc,cam,.25)
        result=peripheral_context(analysis,RenderContext(analysis),30,20)
        states=[v['initial']['characters']['p']['category'] for v in result['shots']]
        self.assertEqual(states,['PERIPHERAL','VISIBLE'])
        self.assertEqual(result['characters']['p']['take_status'],'VISIBLE')
        self.assertEqual(result['characters']['p']['observed_states'],['VISIBLE','PERIPHERAL'])

    def test_vertical_angle_and_turn_in_place(self):
        doc=scene(characters=[character('high','High',(1,4.0,4)),character('turn','Turn',(0,0,4))])
        cam=self.camera(duration=.25)
        cam['character_actions']=[{'char_id':'turn','action':'turn','angle_deg':90,'start_s':0,'end_s':.21}]
        analysis,_=self.analyze(doc,cam,.25)
        self.assertEqual(analysis['character_motion'][0]['status'],'completed')
        narrow=peripheral_context(analysis,RenderContext(analysis),0,0)
        expanded=peripheral_context(analysis,RenderContext(analysis),0,60)
        self.assertEqual(narrow['shots'][0]['initial']['characters']['high']['category'],'OUTSIDE')
        self.assertEqual(expanded['shots'][0]['initial']['characters']['high']['category'],'PERIPHERAL')
        self.assertTrue(any('world_forward' in entry.get('characters',{}).get('turn',{}) for entry in expanded['shots'][0]['changes']))

    def test_many_characters_and_unresolved_geometry(self):
        people = [character('p%02d'%i, 'Person %d'%i, (-25-i,0,4)) for i in range(10)]
        people.append({'char_id':'unknown','name':'Unknown','picture':'<Picture 12>'})
        doc=scene(characters=people)
        analysis,prompt=self.analyze(doc,self.camera())
        result=peripheral_context(analysis,RenderContext(analysis),30,20)
        self.assertEqual(len(result['characters']),11)
        self.assertEqual(result['characters']['unknown']['take_status'],'UNKNOWN')
        self.assertEqual(result['shots'][0]['initial']['characters']['unknown']['reason'],'invalid_or_missing_geometry')
        from spatial_director.render import CHARACTER_PALETTE
        unassigned = set(result['characters']) - set(character_colors(analysis['entities'])) - {'unknown'}
        self.assertTrue(unassigned)
        for char_id in unassigned:
            self.assertEqual(result['characters'][char_id]['rgb'],list(CHARACTER_PALETTE[-1][1]))
        text=compiler_input(prompt,analysis,peripheral_vision=False)
        self.assertIn('invalid_or_missing_geometry',text)

    def test_asymmetric_angles(self):
        doc=scene(characters=[character('left','Left',(-4.5,0,4)),character('right','Right',(4.5,0,4))])
        analysis,_=self.analyze(doc,self.camera())
        left=peripheral_context(analysis,RenderContext(analysis),0,0,40,0)['shots'][0]['initial']['characters']
        right=peripheral_context(analysis,RenderContext(analysis),0,0,0,40)['shots'][0]['initial']['characters']
        self.assertEqual(sorted([left['left']['category'],left['right']['category']]),['OUTSIDE','PERIPHERAL'])
        self.assertEqual(left['left']['category'],right['right']['category'])
        self.assertEqual(left['right']['category'],right['left']['category'])


