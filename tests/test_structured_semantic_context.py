"""The current Render context must compile without the legacy RCS parser."""
import json
from collections import Counter
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from spatial_director import disk_cache
from spatial_director.director_compiler import build_semantic_packet
from spatial_director.semantic_v2.contract import CONTEXT_SCHEMA, parse_contract
import test_rcs_v21 as rcs_tests
from scene_fixtures import character


class StructuredSemanticContextTests(unittest.TestCase):
    def test_scene_without_characters_uses_structured_context(self):
        with tempfile.TemporaryDirectory(prefix='sd-semantic-test-') as folder:
            with patch.object(disk_cache, 'CACHE_DIR', Path(folder)):
                helper = rcs_tests.RcsV21NodeTests()
                result = helper._run(doc=helper._room(characters=[]))
                with patch('spatial_director.director_compiler.rcs_adapter.parse_rcs',
                           side_effect=AssertionError('legacy parser called')):
                    contract, request = build_semantic_packet(result.args[8], result.args[7])
                self.assertTrue(contract.obligations)
                self.assertTrue(json.loads(request)['context']['resolved_cinematic_scene'])

    def test_render_to_semantic_without_legacy_parser(self):
        with tempfile.TemporaryDirectory(prefix='sd-semantic-test-') as folder:
            with patch.object(disk_cache, 'CACHE_DIR', Path(folder)):
                helper = rcs_tests.RcsV21NodeTests()
                people = [('niza', 'Niza', 1), ('chara', 'Chara', 2),
                          ('irma', 'Irma', 3), ('tair', 'Tair', 4)]
                document = helper._room(characters=[
                    character(key, name, (20 if key == 'chara' else index * 0.7 - 1, 0, 2),
                              picture=f'Picture {picture}')
                    for index, (key, name, picture) in enumerate(people)])
                camera = helper._camera()
                speech = {'schema': 'spatialdirector.speech/1', 'complete': True, 'events': [{
                    'event_id': 'speech_01', 'actor_id': 'irma', 'picture': 3,
                    'language': 'English', 'text': 'Look at this.', 'start_s': 0.1, 'end_s': 0.9,
                    'addressee_ids': ['niza', 'chara', 'tair']}], 'unresolved': []}
                prompt = (helper._prompt(camera, extra='<Picture 3>: Irma. Green suit.\n'
                                        '<Picture 4>: Tair. Gold suit.') + '\n[SPEECH EVENTS]\n'
                          + json.dumps(speech) + '\n[/SPEECH EVENTS]\n')
                prompt = prompt.replace('Niza smiles.',
                                        'Niza fills the frame while Chara is slow to appear. '
                                        'At 0.250 s Irma raises her hand.')
                original = ('[SCENE LOCK]\nA room shown in <Picture 5>.\n[TAKE PROMPT]\n'
                            '<Picture 3> her hand resting on the table.\n')
                reference_metadata = json.dumps({'video': {'number': 1},
                                                 'audio': {'number': 1, 'speaker_id': 'irma',
                                                           'voice_id': 'S1'}})
                transport = '{"previs":1,"pictures":[1,2,3,4,5],"audio":[1]}'
                result = helper._run(doc=document, camera=camera, prompt=prompt,
                                     original_take=original, reference_metadata=reference_metadata)
                rcs, facts = result.args[8], result.args[7]
                from spatial_director import nodes
                from spatial_director.previs_cache import ResultCache
                with patch.object(nodes, 'PREVIS_RESULT', ResultCache()):
                    cached = helper._run(doc=document, camera=camera, prompt=prompt,
                                         original_take=original, reference_metadata=reference_metadata)
                self.assertEqual((facts, rcs), (cached.args[7], cached.args[8]))
                self.assertEqual(json.loads(facts)['schema'], CONTEXT_SCHEMA)
                parsed = parse_contract(facts)
                self.assertTrue(parsed.context['records'])
                self.assertTrue(all(record['kind'] for record in parsed.context['records']))
                self.assertTrue(any(record['kind'] == 'PERFORMANCE_EVENT' and
                                    (record['data'] or {}).get('gestures')
                                    for record in parsed.context['records']))
                self.assertTrue(any(record['kind'] == 'AUTHOR_CONFLICT'
                                    for record in parsed.context['records']))
                self.assertEqual(len(parsed.registry.characters()), 4)
                self.assertEqual(parsed.registry.speech[0].addressee_ids, ('niza', 'chara', 'tair'))
                self.assertEqual({entry['entity_id'] for entry in parsed.context['identities']},
                                 {'niza', 'chara', 'irma', 'tair'})
                with patch('spatial_director.director_compiler.rcs_adapter.parse_rcs',
                           side_effect=AssertionError('legacy parser called')), \
                     patch('spatial_director.director_compiler.parse_rcs',
                           side_effect=AssertionError('legacy parser alias called')), \
                     patch('spatial_director.director_compiler.rcs_adapter.parse_context_records',
                           side_effect=AssertionError('legacy record parser called')), \
                     patch('spatial_director.director_compiler.parse_context_records',
                           side_effect=AssertionError('legacy record parser alias called')), \
                     patch('spatial_director.director_compiler.rcs_adapter.declared_counts',
                           side_effect=AssertionError('legacy count parser called')), \
                     patch('spatial_director.director_compiler.declared_counts',
                           side_effect=AssertionError('legacy count parser alias called')), \
                     patch('spatial_director.semantic_v2.prompt_contract._code_map',
                           side_effect=AssertionError('legacy code parser called')):
                    contract, request = build_semantic_packet(
                        rcs, facts, reference_transport=transport)
                    from spatial_director.director_compiler.nodes import SpatialDirectorDirectorInput
                    output = SpatialDirectorDirectorInput.execute(
                        rcs, facts, mode='SEMANTIC CONTRACT', reference_transport=transport)
                    self.assertEqual(json.loads(output.args[0]), json.loads(request))
                    self.assertTrue(json.loads(output.args[1])['packet']['contract']['obligations'])
                    from spatial_director.director_compiler import build_packet, build_placeholder_packet
                    director, director_request = build_packet(rcs, facts)
                    placeholders, placeholder_request = build_placeholder_packet(rcs, facts)
                    from spatial_director.director_compiler.placeholders import dump_protected_packet, load_protected_packet
                    restored_placeholders, _ = load_protected_packet(dump_protected_packet(placeholders))
                    self.assertEqual(restored_placeholders.fragments, placeholders.fragments)
                    self.assertEqual(len(director.subjects), 4)
                    self.assertEqual(director.speech[0].addressee_ids, ('niza', 'chara', 'tair'))
                    self.assertTrue(any(source.at_s is not None and str(source.at_s) == '0.250'
                                        for source in director.performance_sources))
                    self.assertEqual(placeholders.speech[0].addressee_ids, ('niza', 'chara', 'tair'))
                    self.assertTrue(placeholders.fragments)
                    self.assertTrue(json.loads(director_request)['shots'])
                    self.assertTrue(json.loads(director_request)['source_conflicts'])
                    self.assertEqual(json.loads(placeholder_request)['rcs'], rcs)
                    for mode in ('DIRECTOR PERFORMANCE', 'PROTECTED PLACEHOLDERS'):
                        node_output = SpatialDirectorDirectorInput.execute(rcs, facts, mode=mode)
                        self.assertTrue(json.loads(node_output.args[0]))
                        self.assertTrue(json.loads(node_output.args[1]))
                    reformatted = '\n\n' + rcs.replace('\n', '\n\n')
                    reformatted_contract, _ = build_semantic_packet(
                        reformatted, facts, reference_transport=transport)
                    self.assertEqual(contract.obligations, reformatted_contract.obligations)
                    with self.assertRaisesRegex(ValueError, 'checksum'):
                        build_semantic_packet(rcs.replace('RESOLVED CINEMATIC SCENE', 'DIFFERENT SCENE', 1), facts)
                    from spatial_director.semantic_v2.registry_digest import payload_sha256
                    inconsistent = json.loads(facts)
                    inconsistent['structured_context']['metadata']['speech_count'] += 1
                    inconsistent['context_sha256'] = payload_sha256(inconsistent['structured_context'])
                    with self.assertRaisesRegex(ValueError, 'counts disagree'):
                        build_semantic_packet(rcs, json.dumps(inconsistent))
                    from spatial_director.semantic_v2.contract import contract_from_snapshot
                    incomplete = contract_from_snapshot(parsed.payload)
                    incomplete['context_error'] = 'full resolved context could not be exported'
                    with self.assertRaisesRegex(ValueError, 'structured resolved context unavailable'):
                        build_semantic_packet(rcs, json.dumps(incomplete))
                    with self.assertRaisesRegex(ValueError, 'structured resolved context unavailable'):
                        build_packet(rcs, json.dumps(incomplete))
                    with self.assertRaisesRegex(ValueError, 'structured resolved context unavailable'):
                        build_placeholder_packet(rcs, json.dumps(incomplete))
                self.assertTrue(contract.obligations)
                self.assertIn('RESOLVED CINEMATIC SCENE v2.1',
                              json.loads(request)['context']['resolved_cinematic_scene'])
                from spatial_director.semantic_v2.contract import contract_from_snapshot, dump_contract
                from spatial_director.semantic_v2.direct_template import compile_direct_geometry
                self.assertEqual(compile_direct_geometry(json.loads(facts)),
                                 compile_direct_geometry(contract_from_snapshot(parsed.payload)))
                legacy, _ = build_semantic_packet(
                    rcs, dump_contract(contract_from_snapshot(parsed.payload)),
                    reference_transport=transport)
                legacy_facts = dump_contract(contract_from_snapshot(parsed.payload))
                legacy_director, _ = build_packet(rcs, legacy_facts)
                legacy_placeholders, _ = build_placeholder_packet(rcs, legacy_facts)
                self.assertEqual(director.subjects, legacy_director.subjects)
                self.assertEqual(director.speech, legacy_director.speech)
                self.assertEqual(director.video_number, legacy_director.video_number)
                self.assertEqual(director.environment_pictures, legacy_director.environment_pictures)
                for phrase in ('Niza fills the frame', 'her hand resting on the table'):
                    self.assertIn(phrase, ' '.join(s.text for s in director.performance_sources))
                    self.assertIn(phrase, ' '.join(s.text for s in legacy_director.performance_sources))
                self.assertEqual([(s.shot_id, s.start_s, s.end_s, s.character_states)
                                  for s in director.shots],
                                 [(s.shot_id, s.start_s, s.end_s, s.character_states)
                                  for s in legacy_director.shots])
                self.assertEqual([(f.token, f.fact_ids) for f in placeholders.fragments],
                                 [(f.token, f.fact_ids) for f in legacy_placeholders.fragments])
                self.assertEqual([(f.token, f.record_ids) for f in placeholders.fragments],
                                 [(f.token, f.record_ids) for f in legacy_placeholders.fragments])
                for current, previous in zip(placeholders.fragments, legacy_placeholders.fragments):
                    if current.token == '{{SD:WORLD:STAGING}}':
                        for label in ('Niza', 'Chara', 'Irma', 'Tair'):
                            self.assertIn(label, current.text)
                            self.assertIn(label, previous.text)
                    else:
                        self.assertEqual(current.text, previous.text)
                def coverage(value):
                    return {(ob.measurement, ob.shot_id, tuple(ob.fact_ids), ob.fact_query)
                            for ob in value.obligations if ob.fact_ids or ob.fact_query}
                self.assertEqual(coverage(contract), coverage(legacy))
                def content(value):
                    return Counter((ob.category, ob.verification_mode, ob.shot_id, ob.requirement,
                                    ob.measurement, ob.subject_number, ob.picture_number)
                                   for ob in value.obligations)
                self.assertEqual(content(contract), content(legacy))
                self.assertEqual(contract.limitations, legacy.limitations)
                self.assertEqual(contract.conflicts, legacy.conflicts)
                self.assertEqual(json.loads(contract.delivery_spec_json), json.loads(legacy.delivery_spec_json))
                def links(value):
                    return Counter((ob.requirement, tuple(ob.fact_ids), tuple(ob.record_ids), ob.fact_query)
                                   for ob in value.obligations)
                self.assertEqual(links(contract), links(legacy))
                tampered = json.loads(facts)
                tampered['structured_context']['title'] = 'another take'
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    parse_contract(json.dumps(tampered))


if __name__ == '__main__':
    unittest.main()
