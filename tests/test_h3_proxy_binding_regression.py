"""Regression on real source bindings + exact captured final text.
Only the source subset needed for this test is reconstructed. No signed packet,
media routing, ComfyUI or H3 generation is reproduced by these unit tests.
"""
from pathlib import Path
from decimal import Decimal as D
from types import SimpleNamespace as NS
import hashlib, json, unittest, copy
from test_h3_delivery_guard import g, fixture, fact, GOOD, Findings
try:
    from spatial_director.semantic_v2.ontology import Predicate
    from spatial_director.semantic_v2.facts import ReferenceValue
except ModuleNotFoundError as e:
    if e.name not in ('spatial_director','spatial_director.semantic_v2'):raise
    Predicate=ReferenceValue=None

HERE=Path(__file__).resolve().parent
CAP=HERE/'fixtures'/'h3_proxy_production.json'
if not CAP.exists():CAP=HERE/'h3_proxy_production.json'

def check(text,ctx):
    f=Findings();g.check_delivery(text,ctx,f);return f

def data():return json.loads(CAP.read_text(encoding='utf-8'))

class ProxyBindingRegression(unittest.TestCase):
    def test_real_ontology(self):
        if Predicate is None:self.skipTest('ontology not available in isolated archive copy')
        self.assertEqual(Predicate.REFERENCE.value,'reference_binding')
        reg,card,spec,_=fixture()
        for f in reg.facts:
            if f.fact_id=='f7':
                f.predicate=Predicate.REFERENCE
                f.typed_value=lambda:ReferenceValue(picture=1,proxy_color='orange',role='appearance')
        built=g.build_spec(reg,card,spec['transport'],{'P1':'a','P2':'b'})
        self.assertEqual(built['proxies'][0]['color'],'orange')
    def test_source_reference_binding_and_original_scope(self):
        reg,card,_,_=fixture()
        reg.facts.append(fact('new','reference_binding','b',proxy_color='blue'))
        t=g.resolve_transport(card,'{"previs":1,"pictures":[1,2],"audio":[]}')
        spec=g.build_spec(reg,card,t,{'P1':'a','P2':'b'})
        self.assertEqual({p['entity_id']:p['color'] for p in spec['proxies']},{'a':'orange','b':'blue'})
        self.assertEqual(spec['shots'][0]['visible'],['a'])
        self.assertEqual(spec['shots'][0]['cast_scope'],'whole_shot')
    def test_unresolved_or_conflicting_binding_not_guessed(self):
        reg,card,spec,_=fixture()
        reg.facts.append(fact('new','reference_binding','b','unresolved',proxy_color='blue'))
        reg.facts.append(fact('new2','reference_binding','a',proxy_color='green'))
        new=g.build_spec(reg,card,spec['transport'],{'P1':'a','P2':'b'})
        self.assertEqual(new['proxies'],[])
        self.assertEqual(new['shots'],spec['shots'])
    def test_real_source_subset_and_current_capture(self):
        v=data(); p=v['prompt'];self.assertEqual(hashlib.sha256(p.encode()).hexdigest(),v['prompt_sha256'])
        original=v['delivery_contract'];self.assertEqual(original['proxies'],[])
        rows=v['source_proxy_bindings'];self.assertEqual(len(rows),4)
        reg,card,_,_=fixture()
        chars=[NS(source_id=r['entity_id'],label=r['label']) for r in rows]
        reg.characters=lambda:chars;reg.entity_map=lambda:{c.source_id:c for c in chars}
        reg.facts=[fact('ref_'+str(r['subject']),'reference_binding',r['entity_id'],proxy_color=r['color']) for r in rows]
        card.identities=[NS(label=r['label'],subject_number=r['subject'],picture_number=r['picture']) for r in rows]
        card.shots=[];card.records=[]
        rebuilt=g.build_spec(reg,card,original['transport'],{})
        self.assertEqual(rebuilt['proxies'],rows)
        # Reuse actual production shot guards unchanged, injecting only the
        # recovered binding list. This is a captured-context replay, not a
        # claim that full packet assembly was reproduced.
        spec=copy.deepcopy(original);spec['proxies']=rebuilt['proxies']
        ctx=NS(delivery_spec_json=g.canonical(spec),subjects=[NS(label=r['label'],subject_number=r['subject'],picture_number=r['picture'],entity_id=r['entity_id']) for r in rows],environment_subject_number=5,environment_pictures=(5,6,7,8,9),pictures=tuple(range(1,10)),complete=True,duration_s=D(10),shots=[NS(**{**s,'start_s':D(s['start_s']),'end_s':D(s['end_s'])}) for s in v['shots']],speech=[NS(**{**s,'start_s':D(s['start_s']),'end_s':D(s['end_s'])}) for s in v['speech']])
        text,rep=g.repair_delivery(p,ctx)
        self.assertEqual({x[0] for x in rep},{'REFERENCE_PROXY_BINDING'})
        self.assertEqual(len(rep),2) # the existing opening-visible repair scope is unchanged
        self.assertIn('orange proxy in <Video 1>',text)
        self.assertIn('blue proxy in <Video 1>',text)
        before=g._parts(p);after=g._parts(text)
        for key in g.FIELDS:
            if key!='subject_definitions':self.assertEqual(before[key],after[key])
        self.assertEqual(check(text,ctx).items,[])
        self.assertEqual(g.repair_delivery(text,ctx),(text,[]))
        self.assertEqual(spec['shots'],original['shots'])
    def test_no_assigned_video_does_not_create_mapping(self):
        _,_,spec,ctx=fixture();spec['transport'].update(state='absent',number=None)
        ctx.delivery_spec_json=g.canonical(spec)
        text,_=g.repair_delivery(GOOD,ctx)
        self.assertNotIn('<Video ',text)
        self.assertNotIn('orange proxy',text)

class FullGateCurrentCapture(unittest.TestCase):
    def test_strict_final_gate_with_recovered_source_bindings(self):
        try:
            from spatial_director.director_compiler import final_validation as fv
        except ModuleNotFoundError as e:
            if e.name=='spatial_director':self.skipTest('full repository not present in isolated archive copy')
            raise
        v=data();spec=copy.deepcopy(v['delivery_contract']);rows=v['source_proxy_bindings']
        spec['proxies']=rows
        ctx=fv.PromptContext(source='semantic_contract',
            subjects=tuple(fv.CanonicalSubject(entity_id=r['entity_id'],label=r['label'],subject_number=r['subject'],picture_number=r['picture']) for r in rows),
            speech=tuple(fv.CanonicalSpeech(**{**s,'actor_label':next(r['label'] for r in rows if r['entity_id']==s['actor_id']),'language':'English','start_s':D(s['start_s']),'end_s':D(s['end_s'])}) for s in v['speech']),
            shots=tuple(fv.CanonicalShot(**{**s,'shot_id':f"shot_{s['number']:02d}",'start_s':D(s['start_s']),'end_s':D(s['end_s'])}) for s in v['shots']),
            duration_s=D(10),video_number=1,environment_subject_number=5,environment_pictures=(5,6,7,8,9),pictures=tuple(range(1,10)),complete=True,delivery_spec_json=g.canonical(spec))
        text,report=fv.finalize_h3_prompt(v['prompt'],ctx)
        self.assertFalse(report.has_critical)
        self.assertFalse(any(f.severity=='repair' for f in report.findings))
        for key in ('retention','references','speech','montage'):
            self.assertEqual(dict(report.checks)[key],fv.PASS)
        self.assertIn('orange proxy in <Video 1>',text)
        self.assertIn('blue proxy in <Video 1>',text)
        self.assertEqual(g._parts(v['prompt'])['detailed_description'],g._parts(text)['detailed_description'])
        again,r=fv.finalize_h3_prompt(text,ctx)
        self.assertEqual(again,text);self.assertFalse(r.repairs)

if __name__=='__main__':unittest.main()
