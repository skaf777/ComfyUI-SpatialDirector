"""Integration regression tests against the reviewed SpatialDirector repository."""
import json
from decimal import Decimal
import unittest
from director_fixtures import base_spec, build_take, contract_text
from spatial_director.director_compiler import build_semantic_packet, final_validation as fv
from spatial_director.semantic_v2.prompt_contract import dump_semantic_packet, load_semantic_packet, contract_digest

PROMPT = '''subject_definitions:
<Subject 1> is Niza from <Picture 1>.
<Subject 2> is Irma from <Picture 2>.
<Subject 99> is the test room from <Picture 3>.

summary:
[reference generation] Two characters in a quiet room.

retention_analysis:
<Subject 1>: fully_preserved - assigned appearance.
<Subject 2>: fully_preserved - assigned appearance.
<Subject 99>: fully_preserved - environment.

detailed_description:
A quiet scene in <Subject 99>.
[Shot 1] <Subject 1> Niza looks up. <Subject 2> Irma stands still.

overall_soundscape:
Quiet room tone.

non_diegetic_music:
N/A'''

TRANSPORT='{"previs":1,"pictures":[1,2,3],"audio":[]}'


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reg,cls.rcs=build_take(base_spec(include_video_line=False,video_number=None))
        cls.facts=contract_text(reg)
        cls.packet,cls.request=build_semantic_packet(cls.rcs,cls.facts,reference_transport=TRANSPORT)

    def test_hash_and_binding(self):
        packet,_=load_semantic_packet(dump_semantic_packet(self.packet))
        self.assertEqual(contract_digest(packet),packet.contract_sha256)
        self.assertEqual(fv.context_from_contract(packet).video_number,1)
        spec=json.loads(packet.delivery_spec_json)
        request=json.loads(self.request)
        self.assertEqual(request['context']['h3_delivery_contract'],spec)
        self.assertEqual(request['context']['reference_transport']['number'],1)
        self.assertIn('structural video <Video 1>',next(o.requirement for o in packet.obligations if 'structural video <Video 1>' in o.requirement))
        self.assertIn('resolved_cinematic_scene',request['context'])

    def test_changed_transport_is_different_contract(self):
        other,_=build_semantic_packet(self.rcs,self.facts,reference_transport='{"previs":2,"pictures":[1,2,3],"audio":[]}')
        self.assertNotEqual(other.contract_sha256,self.packet.contract_sha256)
        self.assertNotEqual(other.context_id,self.packet.context_id)

    def test_legacy_packet_digest_unchanged(self):
        legacy,_=build_semantic_packet(self.rcs,self.facts)
        self.assertNotIn('delivery_spec',legacy.to_json())
        self.assertEqual(load_semantic_packet(dump_semantic_packet(legacy))[0],legacy)

    def test_gate_repairs_missing_video_and_stays_honest(self):
        prompt,report=fv.finalize_h3_prompt(PROMPT,self.packet)
        self.assertIn('<Video 1> is the structural reference',prompt)
        self.assertIn('<Video 1> (camera, blocking and edit structure): fully_preserved',prompt)
        self.assertIn('No character speaks',prompt)
        self.assertEqual(report.status,fv.UNVERIFIED)
        self.assertEqual(dict(report.checks)['spatial_semantics'],fv.UNVERIFIED)
        self.assertEqual(dict(report.checks)['actual_media_routing'],fv.UNVERIFIED)
        self.assertFalse(report.has_critical)
        again,rep=fv.finalize_h3_prompt(prompt,self.packet)
        self.assertEqual(again,prompt)
        self.assertFalse(rep.repairs)
        with self.assertRaises(fv.FinalPromptError):
            fv.finalize_h3_prompt(prompt.replace('<Video 1>','<Video 2>'),self.packet)

    def test_bad_retention_and_bad_tag_rejected(self):
        good,_=fv.finalize_h3_prompt(PROMPT,self.packet)
        for bad in [good.replace('fully_preserved','made_up',1),good.replace('Irma stands still.','Irma stands still. <camera>')]:
            with self.assertRaises(fv.FinalPromptError): fv.finalize_h3_prompt(bad,self.packet)

    def test_semantic_node_with_comfy(self):
        try:
            import comfy_api
        except ModuleNotFoundError:
            self.skipTest('run with embedded ComfyUI interpreter')
        from spatial_director.director_compiler.nodes import SpatialDirectorDirectorInput,SpatialDirectorDirectorCompiler
        request,packet=SpatialDirectorDirectorInput.execute(self.rcs,self.facts,mode='SEMANTIC CONTRACT',reference_transport=TRANSPORT).args
        first,diag=SpatialDirectorDirectorCompiler.execute(packet,PROMPT,validation_stage='COMPILER').args
        second,diag2=SpatialDirectorDirectorCompiler.execute(packet,first,validation_stage='CORRECTOR').args
        self.assertEqual(first,second)
        self.assertEqual(json.loads(diag)['stage'],'COMPILER')
        self.assertEqual(json.loads(diag2)['stage'],'CORRECTOR')
        self.assertEqual(json.loads(diag2)['status'],'UNVERIFIED')

if __name__=='__main__': unittest.main()
