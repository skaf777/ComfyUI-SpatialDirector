"""Node registration and end-to-end tests for the Director Compiler nodes."""
from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
import sys
import unittest

try:
    import comfy_api  # noqa: F401
    from spatial_director.director_compiler import nodes as director_nodes
    HAVE_COMFY = True
except ModuleNotFoundError:
    HAVE_COMFY = False

from director_fixtures import base_spec, build_take, contract_text, response_for

ROOT = Path(__file__).resolve().parent.parent


@unittest.skipUnless(HAVE_COMFY, 'ComfyUI API is not available in this interpreter')
class DirectorNodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        registry, cls.rcs = build_take(base_spec())
        cls.contract = contract_text(registry)

    def build(self):
        output = director_nodes.SpatialDirectorDirectorInput.execute(self.rcs, self.contract)
        request, packet_text = output.args
        return request, packet_text

    def response(self, packet_text):
        from spatial_director.director_compiler import load_packet
        packet, _ = load_packet(packet_text)
        source = packet.performance_sources[0].source_id
        return response_for(packet, {'shot_01': [
            {'source_id': source, 'actor_id': 'niza', 'kind': 'gesture',
             'text': 'folds her hands', 'start_s': '0.000', 'end_s': '2.000'}]})

    def test_schemas(self):
        schema = director_nodes.SpatialDirectorDirectorInput.define_schema()
        self.assertEqual(schema.node_id, 'SpatialDirectorDirectorInput')
        self.assertEqual(schema.display_name, 'SpatialDirector Director Input')
        self.assertEqual(schema.category, 'SpatialDirector')
        schema = director_nodes.SpatialDirectorDirectorCompiler.define_schema()
        self.assertEqual(schema.node_id, 'SpatialDirectorDirectorCompiler')
        self.assertEqual(schema.display_name, 'SpatialDirector Director Compiler')
        self.assertEqual(schema.category, 'SpatialDirector')

    def test_input_produces_request_and_verified_packet(self):
        request, packet_text = self.build()
        payload = json.loads(request)
        self.assertEqual(payload['schema'], 'spatialdirector.director_request/1')
        self.assertEqual(set(payload), {'schema', 'packet_id', 'take', 'subjects',
                                        'shots', 'response_schema'})
        self.assertEqual(payload['packet_id'], json.loads(packet_text)['sha256'])
        self.assertTrue(request.lstrip().startswith('{'))
        self.assertNotIn('cinematic performance editor', request)
        self.assertNotIn('[DIRECTOR REQUEST]', request)
        data = json.loads(packet_text)
        self.assertEqual(data['schema'], 'spatialdirector.director_packet/1')
        self.assertEqual(len(data['sha256']), 64)

    def test_compiler_returns_six_field_prompt_and_diagnostics(self):
        _, packet_text = self.build()
        prompt, report = director_nodes.SpatialDirectorDirectorCompiler.execute(
            packet_text, self.response(packet_text)).args
        for heading in ('subject_definitions:', 'summary:', 'retention_analysis:',
                        'detailed_description:', 'overall_soundscape:',
                        'non_diegetic_music:'):
            self.assertIn(heading, prompt)
        data = json.loads(report)
        self.assertEqual(data['status'], 'OK')
        self.assertTrue(data['protected']['verified'])
        self.assertEqual(data['shots'], 1)
        self.assertEqual(data['speech_events'], 0)
        for key in ('rcs_characters', 'protected_characters', 'director_request_characters',
                    'director_response_characters', 'h3_prompt_characters', 'h3_prompt_words'):
            self.assertIn(key, data['lengths'])
        self.assertTrue(data['trace'])
        self.assertTrue(all(row['present'] for row in data['headings']))

    def test_tampered_packet_is_rejected(self):
        _, packet_text = self.build()
        data = json.loads(packet_text)
        data['packet']['shots'][0]['camera_text'] += ' Rewritten.'
        with self.assertRaises(ValueError):
            director_nodes.SpatialDirectorDirectorCompiler.execute(
                json.dumps(data), self.response(packet_text))

    def test_unresolved_response_is_rejected(self):
        _, packet_text = self.build()
        response = self.response(packet_text)
        data = json.loads(response)
        data['shots'][0]['events'] = []
        data['unresolved'] = [{'source_id': 'performance_01_01', 'reason': 'no safe wording'}]
        with self.assertRaises(ValueError) as caught:
            director_nodes.SpatialDirectorDirectorCompiler.execute(packet_text,
                                                                     json.dumps(data))
        self.assertIn('performance is incomplete', str(caught.exception))

    def test_a_finished_prompt_runs_the_final_gate(self):
        from spatial_director.director_compiler import load_packet
        _, packet_text = self.build()
        packet, _ = load_packet(packet_text)
        prompt = (
            'subject_definitions:\n'
            '<Subject 1> is Niza from <Picture 1>. The blue mannequin in <Video 1> represents '
            'this character.\n'
            '<Subject 2> is Irma from <Picture 2>. The orange mannequin in <Video 1> represents '
            'this character.\n'
            '<Subject 99> Environment: A plain test room.\n'
            '<Video 1> is the frame-aligned structural and camera reference.\n'
            '\nsummary:\n'
            '[reference generation] A 2.000-second, one-shot take at 24 fps.\n'
            '\nretention_analysis:\n'
            '<Subject 1> (appears in [Shot 1]): fully_preserved - identity and assigned '
            'appearance.\n'
            '<Subject 2> (appears in [Shot 1]): fully_preserved - identity and assigned '
            'appearance.\n'
            '<Video 1> (camera and editing structure): fully_preserved - the assigned structural '
            'role is retained.\n'
            '\ndetailed_description:\n'
            '[Shot 1] <Subject 1> Niza and <Subject 2> Irma stand beside the work table.\n'
            '\noverall_soundscape:\nQuiet room tone.\n'
            '\nnon_diegetic_music:\nN/A\n')
        output, report = director_nodes.SpatialDirectorDirectorCompiler.execute(
            packet_text, prompt).args
        self.assertEqual(output, prompt)
        data = json.loads(report)
        self.assertEqual(data['mode'], 'FINAL PROMPT')
        self.assertEqual(data['status'], 'OK')
        self.assertEqual(data['final_gate']['status'], 'PASS')
        self.assertEqual(data['speech_events'], 0)


@unittest.skipUnless(HAVE_COMFY and (ROOT / 'fixtures/protected_lab03_rcs_v21.txt').exists(),
                     'the LAB-03 RCS v2.1 fixtures are not present')
class ProtectedModeNodeTests(unittest.TestCase):
    """The Director Input mode switch and the compiler's automatic mode detection."""

    @classmethod
    def setUpClass(cls):
        cls.rcs = (ROOT / 'fixtures/protected_lab03_rcs_v21.txt').read_text(encoding='utf-8')
        cls.facts = (ROOT / 'fixtures/director_spatial_facts.json').read_text(encoding='utf-8')
        output = director_nodes.SpatialDirectorDirectorInput.execute(
            cls.rcs, cls.facts, 'PROTECTED PLACEHOLDERS')
        cls.request, cls.packet_text = output.args
        from spatial_director.director_compiler import load_protected_packet
        from test_protected_placeholders import draft_payload
        cls.packet, _ = load_protected_packet(cls.packet_text)
        cls.draft = json.dumps(draft_payload(cls.packet), ensure_ascii=False)

    def test_input_schema_offers_both_modes(self):
        schema = director_nodes.SpatialDirectorDirectorInput.define_schema()
        modes = [item for item in schema.inputs if getattr(item, 'id', '') == 'mode']
        self.assertEqual(len(modes), 1)
        self.assertEqual(list(modes[0].options),
                         ['DIRECTOR PERFORMANCE', 'PROTECTED PLACEHOLDERS', 'SEMANTIC CONTRACT'])
        self.assertEqual(modes[0].default, 'DIRECTOR PERFORMANCE')
        self.assertEqual(len(schema.outputs), 2)

    def test_protected_mode_writes_request_and_packet(self):
        payload = json.loads(self.request)
        self.assertEqual(payload['schema'], 'spatialdirector.placeholder_request/1')
        self.assertEqual(payload['packet_id'], json.loads(self.packet_text)['sha256'])
        self.assertIn('rcs', payload)
        self.assertTrue(payload['rcs'].startswith('RESOLVED CINEMATIC SCENE v2.1'))
        self.assertEqual(len(payload['placeholders']), len(self.packet.fragments))
        self.assertTrue(all(item['required'] for item in payload['placeholders']))
        self.assertNotIn('<Subject 1> is Niza', json.dumps(payload['placeholders']))
        self.assertNotIn('task', payload)
        self.assertNotIn('output_contract', payload)
        for instruction in ('Do not write', 'Use only the supplied tokens', 'Place every',
                            'A required token that is not placed'):
            self.assertNotIn(instruction, self.request)

    def test_compiler_detects_the_protected_packet(self):
        prompt, report = director_nodes.SpatialDirectorDirectorCompiler.execute(
            self.packet_text, self.draft).args
        self.assertNotIn('{{', prompt)
        self.assertIn('[World]', prompt)
        data = json.loads(report)
        self.assertEqual(data['mode'], 'PROTECTED PLACEHOLDERS')
        self.assertEqual(data['status'], 'OK')
        self.assertTrue(data['protected']['verified'])
        self.assertEqual(data['coverage']['facts_total'], 820)
        self.assertEqual(data['shots'], 4)
        self.assertTrue(all(row['present'] for row in data['headings']))
        self.assertTrue(data['trace'])

    def test_default_mode_is_unchanged(self):
        request, packet_text = director_nodes.SpatialDirectorDirectorInput.execute(
            self.rcs, self.facts).args
        payload = json.loads(request)
        self.assertEqual(payload['schema'], 'spatialdirector.director_request/1')
        self.assertEqual(json.loads(packet_text)['schema'],
                         'spatialdirector.director_packet/1')
        self.assertNotIn('task', payload)
        self.assertNotIn('output_contract', payload)
        for instruction in ('Do not restate', 'Use only the supplied entity_id',
                            'Every performance source must be represented'):
            self.assertNotIn(instruction, request)

    def test_a_damaged_packet_is_rejected_by_the_compiler(self):
        data = json.loads(self.packet_text)
        data['packet']['fragments'][0]['text'] += ' Rewritten.'
        with self.assertRaises(ValueError):
            director_nodes.SpatialDirectorDirectorCompiler.execute(json.dumps(data), self.draft)


@unittest.skipUnless(HAVE_COMFY, 'ComfyUI API is not available in this interpreter')
class SemanticContractNodeTests(unittest.TestCase):
    """The SEMANTIC CONTRACT mode of the existing Director Input node."""

    @classmethod
    def setUpClass(cls):
        registry, cls.rcs = build_take(base_spec())
        cls.facts = contract_text(registry)
        output = director_nodes.SpatialDirectorDirectorInput.execute(
            cls.rcs, cls.facts, 'SEMANTIC CONTRACT')
        cls.request, cls.packet_text = output.args
        cls.prompt = (
            'subject_definitions:\n'
            '<Subject 1> is Niza from <Picture 1>. The blue mannequin in <Video 1> represents '
            'this character.\n'
            '<Subject 2> is Irma from <Picture 2>. The orange mannequin in <Video 1> represents '
            'this character.\n'
            '<Subject 99> Environment: A plain test room.\n'
            '<Video 1> is the frame-aligned structural and camera reference.\n'
            '\nsummary:\n'
            '[reference generation] A 2.000-second, one-shot take at 24 fps with Niza and Irma.\n'
            '\nretention_analysis:\n'
            '<Subject 1> (appears in [Shot 1]): fully_preserved - identity and assigned '
            'appearance.\n'
            '<Subject 2> (appears in [Shot 1]): fully_preserved - identity and assigned '
            'appearance.\n'
            '<Video 1> (camera and editing structure): fully_preserved - the assigned structural '
            'role is retained.\n'
            '\ndetailed_description:\n'
            'A static view of a plain test room.\n'
            '[Shot 1] <Subject 1> Niza stands at the west end of the work table with '
            '<Subject 2> Irma. The camera holds a static shot.\n'
            '\noverall_soundscape:\n'
            'Quiet room tone.\n'
            '\nnon_diegetic_music:\n'
            'N/A\n')

    def test_request_and_packet(self):
        payload = json.loads(self.request)
        self.assertEqual(payload['schema'], 'spatialdirector.semantic_contract_request/1')
        self.assertEqual(payload['context_id'], json.loads(self.packet_text)['packet']['context_id'])
        self.assertEqual(self.request.count('RESOLVED CINEMATIC SCENE'), 1)
        self.assertIn('semantic_fact_contract', payload['context'])
        for forbidden in ('task', 'verification_rules', 'audit_contract', 'instructions'):
            self.assertNotIn(forbidden, payload)
            self.assertNotIn(forbidden, payload['context'])
        for instruction in ('EXACT: preserve', 'CONTEXT_ONLY: do not contradict', 'RULES |'):
            self.assertNotIn(instruction, self.request)
        packet = json.loads(self.packet_text)
        self.assertEqual(packet['schema'], 'spatialdirector.semantic_contract_packet/1')

    def test_missing_environment_retention_is_reported(self):
        prompt, report = director_nodes.SpatialDirectorDirectorCompiler.execute(
            self.packet_text, self.prompt).args
        data = json.loads(report)
        self.assertTrue(prompt)
        self.assertEqual(data['status'], 'PARTIALLY_REPAIRED')
        self.assertEqual(data['formal_status'], 'FAIL')
        self.assertTrue(any(f['code'].startswith('RETENTION_') for f in data['final_gate']['findings']))

    def test_compiler_passes_valid_prompt_without_faking_verification(self):
        valid = self.prompt.replace(
            '\n<Video 1> (camera and editing structure):',
            '\n<Subject 99>: fully_preserved - assigned environment.'
            '\n<Video 1> (camera and editing structure):',
            1,
        )
        self.assertNotEqual(valid, self.prompt)

        prompt, report = (
            director_nodes.SpatialDirectorDirectorCompiler.execute(
                self.packet_text, valid,
                validation_stage='COMPILER'
            ).args
        )
        data = json.loads(report)

        self.assertEqual(data['mode'], 'SEMANTIC CONTRACT')
        self.assertEqual(data['status'], 'UNVERIFIED')
        self.assertEqual(data['final_gate']['status'], 'UNVERIFIED')
        self.assertTrue(all(row['present'] for row in data['headings']))
        self.assertIn('<Subject 99>: fully_preserved', prompt)
        self.assertEqual(
            data['counts']['obligations_total'],
            len(json.loads(self.packet_text)['packet']['contract']['obligations'])
        )

        second, report2 = (
            director_nodes.SpatialDirectorDirectorCompiler.execute(
                self.packet_text, prompt,
                validation_stage='CORRECTOR'
            ).args
        )
        self.assertEqual(second, prompt)
        self.assertEqual(
            json.loads(report2)['final_gate']['repairs'], []
        )

    def test_leaked_identifiers_are_reported(self):
        bad = self.prompt + 'See f_0001 and R001.\n'
        prompt, report = director_nodes.SpatialDirectorDirectorCompiler.execute(
            self.packet_text, bad).args
        data = json.loads(report)
        self.assertIn('f_0001', prompt)
        self.assertEqual(data['formal_status'], 'FAIL')
        self.assertTrue(any(f['code'] == 'DOCUMENT_INTERNAL_ID' for f in data['final_gate']['findings']))

    def test_gate_failure_writes_the_input_diagnostics(self):
        from pathlib import Path
        bad = self.prompt.replace('overall_soundscape:\nQuiet room tone.\n\n', '')
        with self.assertRaises(ValueError) as caught:
            director_nodes.SpatialDirectorDirectorCompiler.execute(self.packet_text, bad)
        message = str(caught.exception)
        self.assertIn('[gate diagnostics:', message)
        path = Path(message.split('[gate diagnostics: ', 1)[1].split(']', 1)[0])
        self.assertTrue(path.exists(), path)
        body = path.read_text(encoding='utf-8')
        for marker in ('[PROMPT]', '[CANONICAL SPEECH EVENTS]', '[SHOT TAG PARSING]',
                       '[VALIDATION]', 'overall_soundscape'):
            self.assertIn(marker, body)

    @unittest.skipUnless((ROOT / 'fixtures/protected_lab03_rcs_v21.txt').exists(),
                         'the LAB-03 RCS v2.1 fixtures are not present')
    def test_the_unverified_archive_pair_is_refused_by_the_node(self):
        rcs = (ROOT / 'fixtures/protected_lab03_rcs_v21.txt').read_text(encoding='utf-8')
        facts = (ROOT / 'fixtures/director_spatial_facts.json').read_text(encoding='utf-8')
        with self.assertRaises(ValueError) as caught:
            director_nodes.SpatialDirectorDirectorInput.execute(rcs, facts, 'SEMANTIC CONTRACT')
        self.assertIn('not hash-matched', str(caught.exception))


def load_node_pack():
    """Load the pack's ``__init__.py`` the way ComfyUI does."""
    import spatial_director
    from spatial_director import aligned_previs as real_aligned
    from spatial_director import nodes as real_nodes
    from spatial_director import structure_control as real_structure
    from spatial_director.director_compiler import nodes as real_director

    name = "spatialdirector_pack_under_test"
    spec = importlib.util.spec_from_file_location(name, ROOT / "__init__.py",
                                                 submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    aliases = {name: module, name + ".spatial_director": spatial_director,
               name + ".spatial_director.nodes": real_nodes,
               name + ".spatial_director.structure_control": real_structure,
               name + ".spatial_director.aligned_previs": real_aligned,
               name + ".spatial_director.director_compiler": sys.modules[
                   'spatial_director.director_compiler'],
               name + ".spatial_director.director_compiler.nodes": real_director}
    sys.modules.update(aliases)
    try:
        spec.loader.exec_module(module)
    finally:
        for key in aliases:
            sys.modules.pop(key, None)
    return module


@unittest.skipUnless(HAVE_COMFY, 'ComfyUI API is not available in this interpreter')
class DirectorRegistrationTests(unittest.TestCase):
    def test_both_nodes_are_registered_with_the_existing_ones(self):
        package = load_node_pack()
        extension = asyncio.run(package.comfy_entrypoint())
        nodes = asyncio.run(extension.get_node_list())
        identifiers = [node.define_schema().node_id for node in nodes]
        for identifier in ('SpatialDirectorDirectorInput', 'SpatialDirectorDirectorCompiler',
                           'SpatialDirectorRender', 'SpatialDirectorAlignedPrevis',
                           'SpatialDirectorStructureControl', 'SpatialDirectorH3Compiler'):
            self.assertIn(identifier, identifiers)
        self.assertEqual(len(identifiers), len(set(identifiers)))


if __name__ == '__main__':
    unittest.main()
