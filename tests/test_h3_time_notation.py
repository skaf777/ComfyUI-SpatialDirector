"""Replay both actual 2026-12-12 captures with the saved matching context fields."""
from pathlib import Path
from decimal import Decimal as D
import hashlib, json, re, tempfile, unittest
from spatial_director.director_compiler import final_validation as fv

FIXTURE=Path(__file__).parent/'fixtures'/'h3_time_notation_production.json'
DATA=json.loads(FIXTURE.read_text(encoding='utf-8'))


def context():
    v=DATA['context'].copy()
    v['subjects']=tuple(fv.CanonicalSubject(**s) for s in v['subjects'])
    for key, cls in [('speech',fv.CanonicalSpeech),('shots',fv.CanonicalShot)]:
        v[key]=tuple(cls(**{**s,'start_s':D(s['start_s']),'end_s':D(s['end_s'])}) for s in v[key])
    v['duration_s']=D(v['duration_s'])
    for k in ('pictures','environment_pictures'):v[k]=tuple(v[k])
    return fv.PromptContext(**v)


def raw(stage):
    item=DATA['captures'][stage]
    assert hashlib.sha256(item['prompt'].encode()).hexdigest()==item['sha256']
    return item['prompt']


class TimeNotationTests(unittest.TestCase):
    def test_cut_variants(self):
        for time in ('04.500','4.5','4.500 s','4.5 seconds','0:4.5','00:04.500'):
            with self.subTest(time=time):
                original=f'[Shot 2] At {time}, hard cut to a portrait.'
                fixed, _=fv._normalize_h3_time_notation(original,2)
                self.assertEqual(fixed,'[Shot 2] At 00:04.500, hard cut to a portrait.')
                self.assertEqual(fv._normalize_h3_time_notation(fixed,2),(fixed,[]))
    def test_preserves_spatial_and_dialogue_values(self):
        original='[Shot 2] At 4.500, hard cut. At 1.35 m, a chair stands 0.15 m from a table. From 2.0 to 4.0 m, the floor is grey. From 5.000 to 8.300, <Subject 3> (S1) asks: <d>[English] At 4.500, from 5.000 to 8.300, the line ends at 8.300.</d> The line ends at 8.300; she is silent.'
        fixed, _=fv._normalize_h3_time_notation(original,2)
        self.assertIn('At 1.35 m, a chair stands 0.15 m from a table.',fixed)
        self.assertIn('From 2.0 to 4.0 m, the floor is grey.',fixed)
        self.assertIn('From 00:05.000 to 00:08.300, <Subject 3>',fixed)
        self.assertEqual(re.findall(r'<d>.*?</d>',original),re.findall(r'<d>.*?</d>',fixed))
        self.assertIn('The line ends at 00:08.300;',fixed)
        self.assertEqual(fv._normalize_h3_time_notation(fixed,2),(fixed,[]))
    def test_notation_does_not_invent_or_round(self):
        for s in ('[Shot 2] A new portrait.','[Shot 2] At 4.5009, cut.','[Shot 2] At 4.500 m, the bench appears.', '[Shot 2] At 00:64.500, cut.'):
            self.assertEqual(fv._normalize_h3_time_notation(s,2),(s,[]))
        fixed,_=fv._normalize_h3_time_notation('[Shot 2] At 8.5, cut.',2)
        self.assertIn('00:08.500',fixed)
    def test_explicit_speaker_name_only_on_proved_binding(self):
        c=context();shot=c.shots[1]
        good='[Shot 2] From 00:05.000 to 00:08.300, <Subject 3> (S1) speaks quietly, her eyes on Chara: <d>[English] why are its systems compatible with human biology?</d>'
        text,rep=fv._explicit_speaker_names(good,c,shot,2)
        self.assertTrue(rep);self.assertIn('<Subject 3> (S1) Irma speaks',text)
        self.assertEqual(fv._explicit_speaker_names(text,c,shot,2),(text,[]))
        for bad in (good.replace('<Subject 3>','<Subject 2>'),good.replace('(S1)','(S2)'),good.replace('(S1) speaks','(S1) Chara speaks'),good.replace('why are its systems','what makes its systems')):
            self.assertEqual(fv._explicit_speaker_names(bad,c,shot,2),(bad,[]))


class FullGateCapturedContext(unittest.TestCase):
    def test_both_real_captures(self):
        c=context()
        for stage in ('COMPILER','CORRECTOR'):
            with self.subTest(stage=stage):
                original=raw(stage)
                report0=fv.validate_final_prompt(original,c)
                self.assertIn('MONTAGE_MISSING_TIMECODE',{f.code for f in report0.findings})
                # A name mentioned later in a spatial sentence is not an identity owner.
                self.assertNotIn('IDENTITY_NAME_MISMATCH',{f.code for f in report0.findings})
                text,report=fv.finalize_h3_prompt(original,c)
                self.assertFalse(report.has_critical,report.findings)
                self.assertFalse(any(f.severity=='repair' for f in report.findings),report.findings)
                self.assertEqual(report.status,fv.UNVERIFIED)
                for check in ('montage','speech','retention','references','identity'):
                    self.assertEqual(dict(report.checks)[check],fv.PASS,check)
                self.assertIn('[Shot 2] At 00:04.500,',text)
                self.assertIn('[Shot 3] At 00:07.417,',text)
                self.assertIn('From 00:05.000 to 00:08.300',text)
                self.assertEqual(re.findall(r'<d>.*?</d>',original,re.S),re.findall(r'<d>.*?</d>',text,re.S))
                self.assertEqual(text.count('<scenetrans>'),original.count('<scenetrans>'))
                for section in ('subject_definitions','summary','retention_analysis','overall_soundscape','non_diegetic_music'):
                    def content(p):
                        return re.search(r'(?ms)^'+section+r':\s*\n(.*?)(?=^(?:subject_definitions|summary|retention_analysis|detailed_description|overall_soundscape|non_diegetic_music):|\Z)',p)[1].strip()
                    self.assertEqual(content(original),content(text),section)
                again,r=fv.finalize_h3_prompt(text,c)
                self.assertEqual(again,text);self.assertFalse(r.repairs)
                path=Path(tempfile.gettempdir())/f'SpatialDirector_time_notation_{stage.lower()}_repaired.txt'
                path.write_text(text,encoding='utf-8');print('Repaired capture:',path)
    def test_real_conflicts_still_block(self):
        c=context(); original=raw('CORRECTOR')
        for bad in (original.replace('[Shot 2] At 04.500','[Shot 2] At 08.500'), original.replace('[Shot 2] At 04.500,','[Shot 2]'),original.replace('[Shot 3] At 07.417','[Shot 4] At 07.417'),original.replace('fully_preserved','made_up',1),original.replace('<Video 1>','<Video 2>'),original.replace('From 5.000 to 8.300,','From 1.000 to 8.300,')):
            with self.subTest(case=bad[:100]):
                with self.assertRaises(fv.FinalPromptError):fv.finalize_h3_prompt(bad,c)
        wrong=raw('COMPILER').replace('<Subject 3> (S1) speaks','<Subject 3> (S1) Chara speaks')
        with self.assertRaises(fv.FinalPromptError):fv.finalize_h3_prompt(wrong,c)

if __name__=='__main__':unittest.main()
