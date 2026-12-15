"""Pure Python tests for the authored H3 guard; no ComfyUI or GPU required."""
from decimal import Decimal as D
from types import SimpleNamespace as NS
import json
import unittest
try:
    from spatial_director.director_compiler import delivery_guard as g
except ModuleNotFoundError:
    import delivery_guard as g


def fact(fid,predicate,actor,certainty='resolved',shot=None,object_id=None,**value):
    return NS(fact_id=fid,predicate=predicate,subject_id=actor,certainty=certainty,
              shot_id=shot,object_id=object_id,typed_value=lambda:NS(**value))


def fixture(scope='VISIBILITY_SCOPE | frames=48 | confirmed=P1 in every sampled frame',approx=False):
    chars=[NS(source_id='a',label='Ava'),NS(source_id='b',label='Ben')]
    table=NS(source_id='t',label='work table')
    fs=[fact('f1','visibility','a','proxy_confirmed' if approx else 'raster_confirmed','s',category='V'),
        fact('f2','visibility','b','resolved','s',category='O'),
        fact('f3','screen_bounds','a','proxy_confirmed' if approx else 'raster_confirmed','s',bounds_type='approximate-visible' if approx else 'visible'),
        fact('f4','relative_position','a',relation='station',parent_id='t',side_world='south',end='east',distance_to_end_m=D('.42')),
        fact('f5','distance','a',object_id='t',measurement='base_point_to_footprint',distance_m=D('.27')),
        fact('f6','distance','a',object_id='other',measurement='base_point_to_footprint',distance_m=D('9.9')),
        fact('f7','reference_binding','a',proxy_color='orange')]
    reg=NS(facts=fs,characters=lambda:chars,entity_map=lambda:{x.source_id:x for x in chars+[table]},
           in_shot=lambda sid:[f for f in fs if f.shot_id==sid],speech_complete=True)
    card=NS(video_number=None,environment_text='',identities=[NS(label='Ava',subject_number=1,picture_number=1),NS(label='Ben',subject_number=2,picture_number=2)],
            shots=[NS(number=1,shot_id='s',first_frame=0,last_frame=47)],
            records=[NS(shot_id='s',section='SHOTS',text=scope,record_id='R001')] if scope else [])
    spec=g.build_spec(reg,card,g.resolve_transport(card,'{"previs":1,"pictures":[1,2],"audio":[]}'),{'P1':'a','P2':'b'})
    ctx=NS(delivery_spec_json=g.canonical(spec),subjects=[NS(subject_number=1,picture_number=1),NS(subject_number=2,picture_number=2)],
           shots=[NS(number=1,start_s=D(0),end_s=D(2))],speech=[],complete=True,duration_s=D(2))
    return reg,card,spec,ctx


GOOD='''subject_definitions:
<Subject 1> is Ava from <Picture 1>.
<Subject 2> is Ben from <Picture 2>.

summary:
[reference generation] Ava is seen in a quiet room.

retention_analysis:
<Subject 1>: fully_preserved - identity.
<Subject 2>: fully_preserved - identity.

 detailed_description:
A quiet scene.
[Shot 1] Ava looks up.

overall_soundscape:
N/A

non_diegetic_music:
N/A'''.replace('\n detailed_description:', '\ndetailed_description:')


class Findings:
    def __init__(self): self.items=[]; self.unverified=[]; self.notes=[]
    def critical(self,code,detail,section=None,shot=None): self.items.append(('critical',code,detail))
    def repairable(self,code,detail,section=None,shot=None): self.items.append(('repair',code,detail))
    def unknown(self,text): self.unverified.append(text)
    def note(self,text): self.notes.append(text)


class GuardTests(unittest.TestCase):
    def checked(self,text,ctx):
        f=Findings();g.check_delivery(text,ctx,f);return f
    def test_explicit_transport(self):
        _,card,_,_=fixture()
        blank=g.resolve_transport(card,'')
        self.assertEqual((blank['state'],blank['number'],blank['source']),('declared',1,'production_profile'))
        self.assertEqual(blank['audio'],[1])
        self.assertTrue(blank['production_profile'])
        self.assertEqual(g.resolve_transport(card,'{"previs":0}')['state'],'absent')
        self.assertEqual(g.resolve_transport(card,'{"previs":1}')['number'],1)
        # An explicit previs still wins; the absent audio key keeps the production voice reference.
        self.assertEqual(g.resolve_transport(card,'{"previs":2}')['number'],2)
        self.assertEqual(g.resolve_transport(card,'{"previs":2}')['audio'],[1])
        # A second audio number contradicts the single production voice reference.
        with self.assertRaises(ValueError): g.resolve_transport(card,'{"audio":[2]}')
        with self.assertRaises(ValueError): g.resolve_transport(card,'{"audio":[1,2]}')
        card.video_number=2
        with self.assertRaises(ValueError): g.resolve_transport(card,'{"previs":1}')
    def test_unassigned_rcs_overlay(self):
        rcs='CONTEXT_SHA256=abc\n[IDENTITY]\n[/IDENTITY]\nVIDEO | unassigned | no reference video number is supplied\nAUDIO | unassigned | no reference audio number is supplied\nTask: Ref2VA reference generation + audio reference.'
        _,_,spec,_=fixture();v=g.request_view(rcs,spec['transport'])
        self.assertIn('<Video 1>',v);self.assertNotIn('VIDEO | unassigned',v)
        self.assertNotIn('+ audio reference.',v);self.assertIn('SOURCE_CONTEXT_SHA256=abc',v)
        self.assertIn('VIDEO | unassigned',rcs)
    def test_cast_and_anchor(self):
        _,_,spec,_=fixture();shot=spec['shots'][0]
        self.assertEqual(shot['cast_scope'],'whole_shot')
        self.assertEqual(shot['visible'],['a']);self.assertIn('Exactly 1 character',shot['cast_sentence'])
        self.assertEqual(shot['anchors'][0]['fact_ids'],['f4','f5'])
        self.assertNotIn('9.9',shot['anchors'][0]['sentence'])
    def test_unknown_not_whole_shot(self):
        for scope in ('VISIBILITY_SCOPE | frames=48 | confirmed=P1 in every sampled frame | sampled_states_missing=1',
                      'VISIBILITY_SCOPE | frames=1 | confirmed=P1 in every sampled frame',
                      'VISIBILITY_SCOPE | frames=48 | union=P1',None):
            with self.subTest(scope=scope):
                _,_,spec,_=fixture(scope);self.assertEqual(spec['shots'][0]['cast_scope'],'opening')
        _,_,spec,_=fixture(approx=True);self.assertEqual(spec['shots'][0]['cast_scope'],'unverified')
    def test_repair_idempotent_and_no_false_pass(self):
        _,_,_,ctx=fixture();before=self.checked(GOOD,ctx)
        self.assertIn('REFERENCE_PREVIS_MISSING',[x[1] for x in before.items])
        text,rep=g.repair_delivery(GOOD,ctx);self.assertTrue(rep)
        self.assertIn('<Video 1> is the structural reference',text)
        self.assertIn('Exactly 1 character is visible',text)
        self.assertIn('0.42 m',text);self.assertIn('0.27 m',text)
        self.assertIn('No character speaks',text)
        self.assertIn('orange proxy in <Video 1>',text)
        f=self.checked(text,ctx);self.assertEqual(f.items,[])
        self.assertTrue(any(x.startswith('SPATIAL_SEMANTICS_UNVERIFIED') for x in f.unverified))
        self.assertEqual(g.repair_delivery(text,ctx),(text,[]))
    def test_wrong_picture_video_and_tag(self):
        _,_,_,ctx=fixture();text,_=g.repair_delivery(GOOD,ctx)
        for bad,code in [(text.replace('<Video 1>','<Video 2>'),'REFERENCE_UNKNOWN_VIDEO'),
                         (text.replace('Ava looks up.','Ava looks up. <Picture 9>'),'REFERENCE_UNDECLARED_PICTURE'),
                         (text.replace('Ava looks up.','Ava looks up. <camera>'),'DOCUMENT_UNKNOWN_H3_TAG'),
                         (text.replace('fully_preserved','invalid_marker',1),'RETENTION_VALUE'),
                         (text.replace('[reference generation]','[video editing]'),'TASK_TYPE_STRUCTURAL_ROLE')]:
            with self.subTest(code=code):self.assertIn(code,[x[1] for x in self.checked(bad,ctx).items])
    def test_conflicting_count_side(self):
        _,_,_,ctx=fixture();text,_=g.repair_delivery(GOOD,ctx)
        bad=text.replace('Ava looks up.','Ava stands at the north side of work table. Exactly 2 characters are visible throughout this shot.')
        codes=[x[1] for x in self.checked(bad,ctx).items]
        self.assertIn('CAST_LOCK_CONTRADICTION',codes);self.assertIn('STAGING_LOCK_CONTRADICTION',codes)
    def test_speech_gap_union(self):
        _,_,_,ctx=fixture();ctx.speech=[NS(start_s=D('.3'),end_s=D('.7')),NS(start_s=D('.5'),end_s=D('1')),NS(start_s=D('1.2'),end_s=D('1.8'))]
        gaps=g._speech_gap_sentences(ctx,1)
        self.assertEqual(len(gaps),3);self.assertIn('00:00.300',gaps[0]);self.assertIn('00:01.000 to 00:01.200',gaps[1]);self.assertIn('00:01.800',gaps[2])
    def test_continuity_marker_position(self):
        s=g._insert_guard('[Shot 1] Text.\n<scenetrans>\n<scenetrans>\n',['Guard.'])
        self.assertLess(s.index('Guard.'),s.index('<scenetrans>'))
    def test_reused_audio_does_not_get_silence_guard(self):
        _,_,spec,ctx=fixture();spec['transport']['audio']=[1];ctx.delivery_spec_json=g.canonical(spec)
        text,_=g.repair_delivery(GOOD,ctx);self.assertNotIn('No character speaks',text)
    def test_moving_actor_not_frozen(self):
        reg,card,spec,_=fixture();reg.facts.append(fact('f8','character_move','a',shot='s'))
        new=g.build_spec(reg,card,spec['transport'],{'P1':'a','P2':'b'})
        self.assertEqual(new['shots'][0]['anchors'],[])

if __name__=='__main__': unittest.main()
