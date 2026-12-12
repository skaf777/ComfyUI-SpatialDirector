"""Captured production regression and negative cases. Pure Python; no nodes."""
from pathlib import Path
from decimal import Decimal as D
from types import SimpleNamespace as NS
import hashlib, json, re, unittest
from test_h3_delivery_guard import g, Findings, fixture, GOOD

HERE=Path(__file__).resolve().parent
CAPTURE=HERE/'fixtures'/'h3_retention_production.json'
if not CAPTURE.exists(): CAPTURE=HERE/'h3_retention_production.json'

def captured():
    return json.loads(CAPTURE.read_text(encoding='utf-8'))

def data_context():
    data=captured()['context'].copy()
    data['subjects']=[NS(**s) for s in data['subjects']]
    for key in ('speech','shots'):
        data[key]=[NS(**{**s,'start_s':D(s['start_s']),'end_s':D(s['end_s'])}) for s in data[key]]
    data['duration_s']=D(data['duration_s'])
    return NS(**data)

def checked(text,ctx):
    f=Findings();g.check_delivery(text,ctx,f);return f

def codes(text,ctx):return {x[1] for x in checked(text,ctx).items}

class RetentionRegression(unittest.TestCase):
    def test_exact_capture_and_repair(self):
        data=captured();raw=data['prompt'];ctx=data_context()
        self.assertEqual(hashlib.sha256(raw.encode()).hexdigest(),data['captured_raw_sha256'])
        self.assertTrue({'RETENTION_VALUE','RETENTION_UNDEFINED_LABEL','RETENTION_SUBJECT_MISSING'} <= codes(raw,ctx))
        text,rep=g.repair_delivery(raw,ctx)
        self.assertFalse(checked(text,ctx).items,checked(text,ctx).items)
        p=g._parts(text);old=g._parts(raw)
        self.assertEqual(p['subject_definitions'],old['subject_definitions'])
        self.assertEqual(p['summary'],old['summary'])
        self.assertEqual(re.findall(r'<d>.*?</d>',text,re.S),re.findall(r'<d>.*?</d>',raw,re.S))
        self.assertIn('<Subject 4>: weak_reference',p['retention_analysis'])
        self.assertNotRegex(p['retention_analysis'],r'(?m)^<Picture ')
        self.assertEqual(p['overall_soundscape'],old['overall_soundscape'])
        self.assertEqual(p['non_diegetic_music'],old['non_diegetic_music'])
        self.assertEqual(g.repair_delivery(text,ctx),(text,[]))
        self.assertEqual(sum(r[0]=='RETENTION_ENVIRONMENT_PROVENANCE' for r in rep),3)
    def test_video_prose_variants(self):
        raw=captured()['prompt'];ctx=data_context()
        for verb in ('supplies','provides','defines','is'):
            text,_=g.repair_delivery(raw.replace('<Video 1> supplies','<Video 1> '+verb,1),ctx)
            self.assertEqual(len(re.findall(r'(?m)^<Video 1>\b|^<Video 1> ',g._parts(text)['subject_definitions'])),1)
            self.assertFalse(checked(text,ctx).items)
    def test_actual_duplicate_still_fails(self):
        raw=captured()['prompt'];ctx=data_context()
        bad=raw.replace('\nsummary:', '\n<Video 1> is a second definition.\n\nsummary:',1)
        text,_=g.repair_delivery(bad,ctx)
        self.assertIn('REFERENCE_DUPLICATE_DEFINITION',codes(text,ctx))
    def test_visible_actor_invalid_marker_not_guessed(self):
        raw=captured()['prompt'];ctx=data_context()
        bad=raw.replace('<Subject 4> (<Picture 4>): assigned appearance only; Tair', '<Subject 3> (<Picture 3>): assigned appearance only; Irma')
        text,_=g.repair_delivery(bad,ctx)
        self.assertIn('RETENTION_VALUE',codes(text,ctx))
    def test_wrong_picture_binding_not_repaired(self):
        raw=captured()['prompt'];ctx=data_context()
        bad=raw.replace('<Subject 4> (<Picture 4>): assigned','<Subject 4> (<Picture 2>): assigned')
        text,_=g.repair_delivery(bad,ctx)
        self.assertIn('RETENTION_VALUE',codes(text,ctx))
    def test_missing_env_ownership_not_guessed(self):
        raw=captured()['prompt'];ctx=data_context();ctx.environment_pictures=[5,7,9]
        text,_=g.repair_delivery(raw,ctx)
        self.assertIn('RETENTION_UNDEFINED_LABEL',codes(text,ctx))
    def test_concrete_keyframe_not_merged(self):
        raw=captured()['prompt'];ctx=data_context()
        bad=raw.replace('<Picture 6> (the south open passage):','<Picture 6> ([Shot 1] first frame):')
        text,_=g.repair_delivery(bad,ctx)
        self.assertIn('RETENTION_UNDEFINED_LABEL',codes(text,ctx))
    def test_defined_picture_retains_independent_role(self):
        raw=captured()['prompt'];ctx=data_context()
        raw=raw.replace('\nsummary:', '\n<Picture 6> is the concrete composition anchor for [Shot 1].\n\nsummary:',1)
        text,_=g.repair_delivery(raw,ctx)
        self.assertIn('<Picture 6> (the south open passage): fully_preserved',g._parts(text)['retention_analysis'])
        self.assertFalse(checked(text,ctx).items)
    def test_unknown_marker_still_fails(self):
        raw=captured()['prompt'];ctx=data_context()
        bad=raw.replace('fully_preserved','made_up',1)
        text,_=g.repair_delivery(bad,ctx)
        self.assertIn('RETENTION_VALUE',codes(text,ctx))
    def test_duplicate_picture_rows_still_fail(self):
        raw=captured()['prompt'];ctx=data_context()
        row=next(x for x in raw.splitlines() if x.startswith('<Picture 6> ('))
        bad=raw.replace(row,row+'\n'+row,1)
        text,_=g.repair_delivery(bad,ctx)
        self.assertIn('RETENTION_DUPLICATE_ENTRY',codes(text,ctx))

class FullGateCapturedContext(unittest.TestCase):
    def test_strict_final_gate_with_captured_context(self):
        # Context fields are extracted from the real matching DIRECTOR_REQUEST,
        # not a synthetic DIRECTOR_PACKET or a claim that its hash was verified.
        try:
            from spatial_director.director_compiler import final_validation as fv
        except ModuleNotFoundError as e:
            if e.name=='spatial_director':self.skipTest('full repository not present in isolated test environment')
            raise
        data=captured();v=data['context'].copy()
        v['subjects']=tuple(fv.CanonicalSubject(**s) for s in v['subjects'])
        for key,cls in [('speech',fv.CanonicalSpeech),('shots',fv.CanonicalShot)]:
            v[key]=tuple(cls(**{**s,'start_s':D(s['start_s']),'end_s':D(s['end_s'])}) for s in v[key])
        v['duration_s']=D(v['duration_s']);v['pictures']=tuple(v['pictures']);v['environment_pictures']=tuple(v['environment_pictures'])
        ctx=fv.PromptContext(**v)
        text,report=fv.finalize_h3_prompt(data['prompt'],ctx)
        self.assertFalse(report.has_critical)
        self.assertFalse(any(f.severity=='repair' for f in report.findings))
        self.assertEqual(report.status,fv.UNVERIFIED)
        self.assertEqual(dict(report.checks)['retention'],fv.PASS)
        self.assertEqual(dict(report.checks)['references'],fv.PASS)
        self.assertEqual(dict(report.checks)['speech'],fv.PASS)
        self.assertEqual(dict(report.checks)['montage'],fv.PASS)
        again,r=fv.finalize_h3_prompt(text,ctx)
        self.assertEqual(again,text);self.assertFalse(r.repairs)
        for bad in [text.replace('fully_preserved','made_up',1),text.replace('<Video 1>','<Video 2>')]:
            with self.assertRaises(fv.FinalPromptError):fv.finalize_h3_prompt(bad,ctx)
        # Provide the actual repaired production prompt for inspection before
        # requesting any user restart. Not an output from running ComfyUI.
        import tempfile
        path=Path(tempfile.gettempdir())/'SpatialDirector_retention_production_repaired.txt'
        path.write_text(text,encoding='utf-8');print('Repaired production prompt:',path)

if __name__=='__main__':unittest.main()
