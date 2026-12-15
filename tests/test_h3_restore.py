"""Pure Python regression; never import or execute ComfyUI nodes."""
import json
import unittest
from test_h3_delivery_guard import fixture, GOOD, Findings, g

class RestoreTests(unittest.TestCase):
    def test_authored_previs_only_when_explicit(self):
        _,card,_,_=fixture()
        source='SOURCE AUTHORITY: Geometry is resolved. <Video 1> is the corresponding previs. This text supplies appearance only.'
        t=g.resolve_transport(card,'',author_text=source)
        # Blank now resolves to the production assignment, not to "unknown".
        self.assertEqual((t['state'],t['number'],t['source']),('declared',1,'production_profile'))
        self.assertEqual(t['audio'],[1]);self.assertIsNone(t['pictures'])
        self.assertEqual(g.resolve_transport(card,'',author_text='A figure in <Video 1>.')['state'],'declared')
        self.assertEqual(g.resolve_transport(card,'{"previs":0}',author_text=source)['state'],'absent')
        self.assertEqual(g.resolve_transport(card,'{"previs":2}',author_text=source)['number'],2)
        view=g.request_view('[IDENTITY]\n[/IDENTITY]\nVIDEO | unassigned | no reference video number is supplied',t)
        self.assertIn('PRODUCTION_PROFILE',view);self.assertIn('<Video 1>',view)
        with self.assertRaises(ValueError):
            g.resolve_transport(card,'',author_text=source+'\nSOURCE AUTHORITY: <Video 2> is the corresponding previs.')
    def test_explicit_offscreen_line_normalized_and_idempotent(self):
        _,_,_,ctx=fixture()
        draft=GOOD.replace('<Subject 2>: fully_preserved - identity.','Ben (<Subject 2>) remains wholly off-screen; no visual retention scope is claimed for him.')
        prompt,rep=g.repair_delivery(draft,ctx)
        self.assertIn('<Subject 2>: weak_reference',prompt)
        self.assertNotIn('no visual retention scope',prompt)
        f=Findings();g.check_delivery(prompt,ctx,f);self.assertEqual(f.items,[])
        self.assertEqual(g.repair_delivery(prompt,ctx),(prompt,[]))
    def test_two_offscreen_subjects_have_separate_numbered_retention(self):
        from types import SimpleNamespace
        _,_,_,ctx=fixture()
        ctx.subjects.append(SimpleNamespace(subject_number=4,picture_number=4))
        spec=json.loads(ctx.delivery_spec_json);spec['transport']['pictures']=[1,2,4]
        ctx.delivery_spec_json=g.canonical(spec)
        draft=GOOD.replace('<Subject 2> is Ben from <Picture 2>.','<Subject 2> is Ben from <Picture 2>.\n<Subject 4> is Cal from <Picture 4>.')
        draft=draft.replace('<Subject 2>: fully_preserved - identity.','Ben (<Subject 2>) and Cal (<Subject 4>) remain wholly off-screen; no visual retention scope is claimed for them.')
        prompt,_=g.repair_delivery(draft,ctx)
        for n in (2,4): self.assertIn(f'<Subject {n}>: weak_reference',prompt)
        f=Findings();g.check_delivery(prompt,ctx,f);self.assertEqual(f.items,[])
        self.assertEqual(g.repair_delivery(prompt,ctx),(prompt,[]))
    def test_visible_subject_not_marked_weak_by_group(self):
        _,_,_,ctx=fixture()
        draft=GOOD.replace('<Subject 1>: fully_preserved - identity.\n<Subject 2>: fully_preserved - identity.','Ava (<Subject 1>) and Ben (<Subject 2>) remain wholly off-screen; no visual retention scope is claimed for them.')
        prompt,_=g.repair_delivery(draft,ctx)
        self.assertIn('remain wholly off-screen',prompt)
        f=Findings();g.check_delivery(prompt,ctx,f)
        self.assertIn('RETENTION_INVALID_ENTRY',[x[1] for x in f.items])
    def test_missing_other_retention_still_fails(self):
        _,_,_,ctx=fixture()
        text,_=g.repair_delivery(GOOD.replace('<Subject 2>: fully_preserved - identity.',''),ctx)
        f=Findings();g.check_delivery(text,ctx,f)
        self.assertIn('RETENTION_MISSING_ENTRY',[x[1] for x in f.items])

class PacketRestoreTests(unittest.TestCase):
    def test_compiler_draft_corrector_strict(self):
        # Ordinary functions only; no node imports or execution.
        from test_h3_delivery_integration import PROMPT,TRANSPORT
        from director_fixtures import base_spec,build_take,contract_text
        from spatial_director.director_compiler import build_semantic_packet,final_validation as fv
        reg,rcs=build_take(base_spec(include_video_line=False,video_number=None))
        packet,_=build_semantic_packet(rcs,contract_text(reg),reference_transport=TRANSPORT)
        good,_=fv.finalize_h3_prompt(PROMPT,packet)
        bad=good.replace('fully_preserved','made_up',1)
        draft,report=fv.finalize_h3_prompt(bad,packet,allow_draft=True)
        self.assertEqual(report.status,'DRAFT_NEEDS_CORRECTION')
        self.assertTrue(report.has_critical)
        self.assertIn('made_up',draft)
        with self.assertRaises(fv.FinalPromptError):fv.finalize_h3_prompt(draft,packet)
        self.assertFalse(fv.finalize_h3_prompt(good,packet)[1].has_critical)

if __name__=='__main__':unittest.main()
