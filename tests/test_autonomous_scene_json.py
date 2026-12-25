"""ComfyUI graph validation for the optional Scene JSON input."""
import asyncio
import copy
import json
import math
import unittest
from unittest import mock

import execution
import nodes
from comfy_execution.graph_utils import ExecutionBlocker
from spatial_director.cinematic_keyframes.unified_nodes import SpatialDirectorVisionDirectorV2


class TextSource:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {}}
    RETURN_TYPES = ('STRING',)
    FUNCTION = 'run'
    def run(self):
        return ('scene',)


class TextOutput:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'text': ('STRING', {})}}
    RETURN_TYPES = ()
    FUNCTION = 'run'
    OUTPUT_NODE = True
    def run(self, text):
        return ()


def inputs():
    schema = SpatialDirectorVisionDirectorV2.INPUT_TYPES()
    return {name: config[1].get('default', '') for name, config in schema['required'].items()}


class SceneJsonValidationTests(unittest.TestCase):
    def test_registered_schema_and_graph_validation(self):
        schema = SpatialDirectorVisionDirectorV2.INPUT_TYPES()
        self.assertIn('scene_json', schema['optional'])
        self.assertNotIn('scene_json', schema['required'])
        mapping = {'SpatialDirectorVisionDirectorV2': SpatialDirectorVisionDirectorV2,
                   'SceneJsonTestOutput': TextOutput, 'SceneJsonTestSource': TextSource}
        with mock.patch.dict(nodes.NODE_CLASS_MAPPINGS, mapping):
            for autonomous, timeline, connected in ((True, 'timeline', False), (True, '', False),
                                                     (False, '', True), (False, '', False)):
                with self.subTest(autonomous=autonomous, timeline=timeline, connected=connected):
                    values = inputs()
                    values['autonomous'] = autonomous
                    if timeline:
                        values['autonomous_timeline'] = timeline
                    if connected:
                        values['scene_json'] = ['3', 0]
                    prompt = {'1': {'class_type': 'SpatialDirectorVisionDirectorV2', 'inputs': values},
                              '2': {'class_type': 'SceneJsonTestOutput', 'inputs': {'text': ['1', 0]}},
                              '3': {'class_type': 'SceneJsonTestSource', 'inputs': {}}}
                    result = asyncio.run(execution.validate_prompt('scene-json-test', copy.deepcopy(prompt), None))
                    self.assertTrue(result[0], result)

    def test_fingerprint_ignores_scene_only_in_autonomous_mode(self):
        cls = SpatialDirectorVisionDirectorV2
        options = dict(autonomous=True, autonomous_timeline='manual', enabled=True)
        self.assertEqual(cls.fingerprint_inputs(scene_json='first', **options),
                         cls.fingerprint_inputs(scene_json='second', **options))
        self.assertTrue(math.isnan(cls.fingerprint_inputs(autonomous=True, enabled=True)))
        self.assertNotEqual(cls.fingerprint_inputs(scene_json='first'), cls.fingerprint_inputs(scene_json='second'))
        self.assertNotEqual(cls.fingerprint_inputs(scene_json='first', autonomous=True, enabled=False),
                            cls.fingerprint_inputs(scene_json='second', autonomous=True, enabled=False))

    def test_auto_and_legacy_execute_without_scene(self):
        packet = '[SCENE LOCK]\nRoom\n[TAKE PROMPT]\nAction\n[TAKE PACKET JSON]\n' + json.dumps({'characters': []}) + '\n[/TAKE PACKET JSON]'
        with mock.patch('spatial_director.cinematic_keyframes.unified_nodes.autonomous_analysis.analyze', return_value='CATALOG READY') as analyze, \
             mock.patch('spatial_director.cinematic_keyframes.unified_nodes.vision_director.direct', side_effect=AssertionError('LLM called')):
            output = SpatialDirectorVisionDirectorV2.execute('system', 'skill', packet, autonomous=True)
            self.assertEqual(output.args[2], 'CATALOG READY')
            self.assertIsInstance(output.args[0], ExecutionBlocker)
            analyze.assert_called_once()
            with self.assertRaisesRegex(ValueError, 'SCENE_JSON is required'):
                SpatialDirectorVisionDirectorV2.execute('system', 'skill', packet, autonomous=False)


if __name__ == '__main__':
    unittest.main()
