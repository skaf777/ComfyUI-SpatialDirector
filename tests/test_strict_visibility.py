"""The three text switches are independent; visibility comes from the existing raster."""
import itertools
import json
import unittest
from unittest.mock import patch

import numpy as np

from scene_fixtures import analyze, box, camera_doc, character, scene, shot, static_camera, storyboard
from spatial_director.compiler import compiler_input
from spatial_director.nodes import SpatialDirectorRender
from spatial_director.previs_cache import ResultCache


def section(text, name):
    return text.split('[' + name + ']', 1)[1].split('[/' + name + ']', 1)[0].strip()


class StrictVisibility(unittest.TestCase):
    def setUp(self):
        self.doc = scene(objects=[box('table', 'Work table', (0, .7, 0), (1.2, .6, 1)),
                                  box('micro', 'Microscope', (0, 1, 0), (.2, .2, .2)),
                                  box('outside', 'Outside object', (5, 0, 0), (.5, .5, .5))],
                         characters=[character('alice', 'Alice', (0, 0, -1.5), size=(.8, 1.9, .5)),
                                     character('bob', 'Bob', (1, 0, .5), orientation_deg=90)])
        self.camera = camera_doc([shot('s', 0, .25, static_camera((0, 1.5, -5), (0, 1.2, 0), 45))], .25)
        self.analysis, self.prompt = analyze(self.doc, self.camera, .25)

    def test_all_eight_combinations(self):
        results = {}
        for full, occ, strict in itertools.product((False, True), repeat=3):
            with self.subTest(full=full, occ=occ, strict=strict):
                text = compiler_input(self.prompt, self.analysis, report_object_occlusion=occ,
                                      full_spatial_context=full, strict_visibility=strict)
                results[full, occ, strict] = text
                composition = section(text, 'RENDERED SHOT COMPOSITION')
                visible_description, orientation = section(text, 'SHOT COMPOSITION DESCRIPTION').split('CAMERA-RELATIVE ORIENTATION:')
                not_visible = composition.split('NOT VISIBLE:')[1].split('DEPTH ORDER')[0]
                if strict:
                    self.assertIn('"Microscope"', not_visible)
                    self.assertNotIn('"Microscope"', visible_description)
                    self.assertNotIn('"micro"', composition.split('DEPTH ORDER')[1].split('COMPOSITION CHANGES')[0])
                    self.assertIn('"Work table"', visible_description)
                    self.assertIn('visible-bbox=', next(line for line in composition.splitlines() if '"Work table"' in line))
                else:
                    self.assertNotIn('"Microscope"', not_visible)
                    self.assertIn('"Microscope"', visible_description)
                self.assertIn('"Microscope"', orientation)
                self.assertIn('object centre', orientation)
                self.assertEqual('Outside object' in section(text, 'SCENE JSON'), full)
                self.assertEqual('Outside object' in orientation, full)
                projection = json.loads(section(text, 'SCENE PROJECTION JSON'))
                micro = next(item for item in projection['shots'][0]['objects'] if item['id'] == 'micro')['initial']
                self.assertEqual('visibility' in micro, occ)
                if occ:
                    self.assertEqual(micro['visibility']['state'], 'fully_occluded_sampled')
                    self.assertIn('occluded-by IDs=', next(line for line in composition.splitlines() if '"Microscope"' in line))
                else:
                    self.assertNotIn('occluded-by IDs=', next(line for line in composition.splitlines() if '"Microscope"' in line))
        for full, occ in itertools.product((False, True), repeat=2):
            for name in ('SCENE JSON', 'SPATIAL_TEXT', 'SCENE PROJECTION JSON'):
                self.assertEqual(section(results[full, occ, False], name), section(results[full, occ, True], name))

    def test_node_cache_and_base_render_across_eight_combinations(self):
        import spatial_director.nodes as nodes
        old = nodes.PREVIS_RESULT, nodes.PREVIS_BASE
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE = ResultCache(), ResultCache()
        try:
            outputs = []
            with patch('spatial_director.nodes.render_frames', wraps=nodes.render_frames) as render:
                for full, occ, peripheral in itertools.product((False, True), repeat=3):
                    output = SpatialDirectorRender.execute(storyboard(self.camera), json.dumps(self.doc), .25,
                                                           full_spatial_context=full, report_object_occlusion=occ,
                                                           peripheral_vision=peripheral)
                    outputs.append(output)
                    self.assertIs(output, SpatialDirectorRender.execute(storyboard(self.camera), json.dumps(self.doc), .25,
                                  full_spatial_context=full, report_object_occlusion=occ, peripheral_vision=peripheral))
                self.assertEqual(render.call_count, 1)
            for output in outputs[1:]:
                np.testing.assert_array_equal(outputs[0].args[4].numpy(), output.args[4].numpy())
                self.assertEqual(outputs[0].args[1], output.args[1])
                base_debug = json.loads(outputs[0].args[6])
                actual_debug = json.loads(output.args[6])
                base_debug.pop('peripheral_vision', None)
                actual_debug.pop('peripheral_vision', None)
                self.assertEqual(base_debug, actual_debug)
            self.assertNotEqual(ResultCache.key('p', 's', 1, strict_visibility=False),
                                ResultCache.key('p', 's', 1, strict_visibility=True))
            schema = {item.id: item for item in SpatialDirectorRender.define_schema().inputs}
            self.assertTrue(schema['peripheral_vision'].default)
            self.assertTrue(schema['peripheral_vision'].optional)
        finally:
            nodes.PREVIS_RESULT, nodes.PREVIS_BASE = old

    def test_reveal_by_moving_character_is_visibility_change(self):
        doc = scene(objects=[box('micro', 'Microscope', (0, 1, 0), (.25, .25, .25))],
                    characters=[character('blocker', 'Blocker', (0, 0, -1.5), size=(1.2, 1.9, .5))])
        camera = camera_doc([shot('s', 0, 2, static_camera((0, 1.5, -5), (0, 1.1, 0), 45))], 2)
        camera['character_actions'] = [dict(char_id='blocker', action='move_to', position_m=[2, -1.5], start_s=0, end_s=2)]
        analysis, prompt = analyze(doc, camera, 2)
        for occ in (False, True):
            text = compiler_input(prompt, analysis, report_object_occlusion=occ, strict_visibility=True)
            description = section(text, 'SHOT COMPOSITION DESCRIPTION').split('CAMERA-RELATIVE ORIENTATION:')[0]
            self.assertIn('"Microscope" ["micro"] becomes visible', description)
            self.assertNotIn('"Microscope" ["micro"] enters the frame', description)


if __name__ == '__main__':
    unittest.main()
