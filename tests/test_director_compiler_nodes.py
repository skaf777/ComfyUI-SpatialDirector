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
        self.assertEqual(set(payload), {'schema', 'packet_id', 'task', 'take', 'subjects',
                                        'shots', 'output_contract'})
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
