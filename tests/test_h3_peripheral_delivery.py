"""Peripheral transport regression against the real source layout and capture.
These tests do not generate or verify video. All run in the full repository.
"""
from pathlib import Path
from decimal import Decimal as D
from types import SimpleNamespace as NS
import ast
import copy
import inspect
import json
import unittest
from test_h3_delivery_guard import g, fixture, fact, GOOD, Findings
from spatial_director.semantic_v2 import extract
from spatial_director import rcs_context_ir as rcs
from spatial_director.unified_spatial_facts import visibility_state
from spatial_director.director_compiler import final_validation as fv

CAP = Path(__file__).parent / 'fixtures' / 'h3_peripheral_capture.json'


def data():
    return json.loads(CAP.read_text(encoding='utf-8'))


def check(text, ctx):
    findings = Findings()
    g.check_delivery(text, ctx, findings)
    return findings


def capture_spec():
    """Rebuild only the visibility/reference slice needed by build_spec.
    Exact signed Director packet and render data are not reconstructed here.
    """
    v = data()
    original = v['delivery_contract']
    rows = original['proxies']
    codes = {'P1':'chara','P2':'niza','P3':'tair','P4':'irma'}
    chars = [NS(source_id=r['entity_id'], label=r['label']) for r in rows]
    reg, card, _, _ = fixture()
    reg.characters = lambda: chars
    reg.entity_map = lambda: {c.source_id:c for c in chars}
    reg.in_shot = lambda sid: [f for f in reg.facts if f.shot_id == sid]
    card.identities = [NS(label=r['label'],subject_number=r['subject'],picture_number=r['picture']) for r in rows]
    reg.facts = [fact('ref_'+str(r['subject']),'reference_binding',r['entity_id'],proxy_color=r['color']) for r in rows]
    for key, category in [('irma','V'),('chara','O'),('niza','E'),('tair','E')]:
        reg.facts.append(fact('vis_'+key,'visibility',key,'raster_confirmed' if category=='V' else 'resolved', 'shot_01',category=category))
    reg.facts.append(fact('bounds_irma','screen_bounds','irma','raster_confirmed','shot_01',bounds_type='visible'))
    card.shots = [NS(number=1,shot_id='shot_01',first_frame=0,last_frame=119)]
    card.records = [NS(shot_id='shot_01',section='SHOTS',text='VISIBILITY_SCOPE | frames=120 | confirmed=P4 in every sampled frame',record_id='R109')]
    result = g.build_spec(reg,card,original['transport'],codes)
    return v, result


class PeripheralDeliveryTests(unittest.TestCase):
    def test_extract_reads_real_character_namespace(self):
        # Execute the two actual source assignments, not a separately invented
        # implementation. The complete registry is tested by the existing suite.
        tree = ast.parse(inspect.getsource(extract.build_registry))
        selected = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
                name=node.targets[0].id
                if name in ('peripheral_initial','peripheral_entry'):
                    self.assertNotIn(name,selected)
                    selected[name]=node
        self.assertEqual(set(selected),{'peripheral_initial','peripheral_entry'})
        code=compile(ast.Module(body=[selected['peripheral_initial'],selected['peripheral_entry']],type_ignores=[]),'peripheral assignments','exec')
        char={'category':'PERIPHERAL','bbox':[1.01,.2,1.2,.7]}
        obj={'category':'PERIPHERAL','bbox':[-.2,.2,-.01,.7]}
        for is_character, key, initial, expected in (
                (True,'a',{'characters':{'a':char},'entities':{'a':obj}},char),
                (False,'a',{'characters':{'a':char},'entities':{'a':obj}},obj),
                (True,'a',{'entities':{'a':obj}},{}),
                (False,'a',{'characters':{'a':char}},{}),
                (True,'a',{},{})):
            with self.subTest(is_character=is_character,initial=initial):
                env={'peripheral_shot':{'initial':initial},'entity':NS(is_character=is_character),'key':key}
                exec(code,env)
                self.assertEqual(env['peripheral_entry'],expected)
                if is_character and expected==char:
                    state=visibility_state(NS(is_character=True,present=True,kind='character',key=key),
                        {'status':'outside','camera_visible':False,'bounds_type':'approximate-projected'},env['peripheral_entry'],False,'test')
                    self.assertEqual(state.value['category'],'E')
                    self.assertFalse(state.value['raster_pixels'])
    def test_rcs_emits_existing_peripheral_side_for_character(self):
        chars={'a':NS(is_character=True,kind='character'),'b':NS(is_character=True,kind='character')}
        facts=[fact('v1','visibility','a',category='E'),fact('v2','visibility','b',category='O')]
        # _offscreen compares the actual typed Predicate value; use real enum.
        from spatial_director.semantic_v2.ontology import Predicate
        for f in facts:f.predicate=Predicate.VISIBILITY
        scene=NS(views={},entities=chars,shot_facts=lambda sid:facts,code=lambda key:{'a':'P1','b':'P2'}[key])
        rows=[]
        index=NS(add=lambda section,text,**kw:rows.append((text,kw)))
        rcs._offscreen(scene,index,NS(shot_id='s'),{'a':{'peripheral':{'bbox':[1.01,.2,1.2,.7]},'depth':3.0}})
        out='\n'.join(x[0] for x in rows)
        self.assertIn('PERIPHERAL | P1 | position=beyond_screen_right',out)
        self.assertNotIn('PERIPHERAL | P2',out)
        self.assertEqual(rows[0][1]['fact_ids'],('v1',))
    def test_capture_preserves_raster_and_peripheral_separately(self):
        v, result = capture_spec()
        screen=next(l for l in v['first_shot_rcs'].splitlines() if l.startswith('PERIPHERAL:'))
        self.assertIn('P2',screen); self.assertIn('P3',screen)
        self.assertTrue(any('Niza' in l and 'outside the frame' in l for l in v['first_shot_contract']))
        old=v['delivery_contract']['shots'][0]
        shot=result['shots'][0]
        self.assertEqual(shot['visible'],old['visible'])
        self.assertEqual(shot['cast_scope'],old['cast_scope'])
        self.assertEqual(shot['peripheral'],['niza','tair'])
        self.assertIn('Irma (<Subject 3>, <Picture 3>)',shot['cast_sentence'])
        self.assertNotIn('Exactly',shot['cast_sentence'])
        self.assertEqual(result['proxies'],v['delivery_contract']['proxies'])
    def test_peripheral_off_keeps_existing_guard(self):
        _,_,spec,_=fixture()
        self.assertNotIn('peripheral',spec['shots'][0])
        self.assertIn('Exactly 1 character',spec['shots'][0]['cast_sentence'])
    def test_repair_does_not_exclude_selected_peripheral(self):
        reg,card,old,ctx=fixture()
        f=next(f for f in reg.facts if f.fact_id=='f2')
        f.typed_value=lambda:NS(category='E')
        reg.facts.append(fact('ref_b','reference_binding','b',proxy_color='green'))
        spec=g.build_spec(reg,card,old['transport'],{'P1':'a','P2':'b'})
        ctx.delivery_spec_json=g.canonical(spec)
        repaired,notes=g.repair_delivery(GOOD,ctx)
        self.assertIn('green proxy in <Video 1>',repaired)
        self.assertNotIn('Exactly 1 character',repaired)
        self.assertEqual(check(repaired,ctx).items,[])
        self.assertEqual(g.repair_delivery(repaired,ctx),(repaired,[]))
        self.assertEqual(spec['shots'][0]['visible'],['a'])
        self.assertEqual(spec['shots'][0]['peripheral'],['b'])
    def test_master_speech_form_at_strict_gate(self):
        v, rebuilt=capture_spec()
        spec=copy.deepcopy(v['delivery_contract'])
        spec['shots'][0]['peripheral']=rebuilt['shots'][0]['peripheral']
        old=spec['shots'][0]['cast_sentence']
        spec['shots'][0]['cast_sentence']=rebuilt['shots'][0]['cast_sentence']
        # This is a regression fixture ONLY; do not deliver this as a user prompt.
        candidate=v['final_prompt'].replace(old,spec['shots'][0]['cast_sentence'],1)
        candidate=candidate.replace('Chara, Niza and Tair remain outside the image at their stations.','Niza (<Subject 1>, <Picture 1>, green proxy) remains at her peripheral station to the right of Irma; the near-edge composition retains the assigned peripheral context, including Tair at his own peripheral station. Chara remains outside the image.',1)
        old_clause='From 00:05.000 to 00:08.300, <Subject 3> (S1) speaks with a quiet, controlled unease, her eyes on Chara throughout and her folded hands still; her lips and jaw articulate the words naturally within that interval:'
        master_clause='At 00:05.000, <Subject 3> Irma (<Picture 3>), (S1), begins speaking with a quiet, controlled unease, her eyes on Chara throughout and her folded hands still, ending at 00:08.300:'
        self.assertIn(old_clause,candidate)
        candidate=candidate.replace(old_clause,master_clause,1)
        ctx=fv.PromptContext(source='semantic_contract',subjects=tuple(fv.CanonicalSubject(entity_id=r['entity_id'],label=r['label'],subject_number=r['subject'],picture_number=r['picture']) for r in spec['proxies']),
            speech=(fv.CanonicalSpeech(**{**v['speech'],'start_s':D(v['speech']['start_s']),'end_s':D(v['speech']['end_s'])}),),
            shots=tuple(fv.CanonicalShot(**{**s,'start_s':D(s['start_s']),'end_s':D(s['end_s'])}) for s in v['shots']),duration_s=D(10),video_number=1,environment_subject_number=5,environment_pictures=(5,6,7,8,9),pictures=tuple(range(1,10)),complete=True,delivery_spec_json=g.canonical(spec))
        output,report=fv.finalize_h3_prompt(candidate,ctx)
        self.assertFalse(report.has_critical,[str(f) for f in report.findings])
        self.assertFalse(any(f.severity=='repair' for f in report.findings))
        self.assertIn(master_clause,output)
        self.assertEqual(output.count('<d>'),1)
        self.assertNotIn('<scenetrans>',output)
        self.assertEqual(dict(report.checks)['speech'],fv.PASS)
        again,r=fv.finalize_h3_prompt(output,ctx)
        self.assertEqual(again,output);self.assertFalse(r.repairs)


if __name__=='__main__':unittest.main()
