"""Regression coverage for the unchanged real Render contract."""
import hashlib
from pathlib import Path
import re
import unittest

from spatial_director.semantic_v2.pipeline import compile_contract


FIXTURE = Path(__file__).parent / 'fixtures' / 'semantic_v2_lab03_real_fixture.json'
SHA256 = '23cc9d6a7f8a1acc323909542a313d32d50b91d0c79d4fd45ca0cb1e0e63e9fd'
SPEECH = 'why are its systems compatible with human biology?'


class RealContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = FIXTURE.read_bytes()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise AssertionError('real fixture changed')
        cls.contract = data.decode('utf-8')
        cls.result = compile_contract(cls.contract)

    def test_complete_deterministic_compilation(self):
        result = self.result
        self.assertEqual(len(result.plan.registry.facts), 886)
        self.assertFalse(result.manifest.coverage['missing_required'])
        self.assertFalse(result.manifest.coverage['missing_compositional'])
        self.assertEqual(result.prompt, compile_contract(self.contract).prompt)
        for heading in ('subject_definitions:', 'summary:', 'retention_analysis:',
                        'detailed_description:', 'overall_soundscape:', 'non_diegetic_music:'):
            self.assertEqual(result.prompt.count(heading), 1)
        for fragment in result.manifest.fragments:
            self.assertIn(fragment.text, result.prompt, fragment.fragment_id)

    def test_compact_prompt_omits_technical_measurements(self):
        result = self.result
        prompt = result.prompt
        # A compact take, not a mathematical report.
        self.assertLess(len(prompt.split()), 4800)
        # The full projection never reaches natural language; the fact stays typed.
        projection = result.plan.registry.by_id()['f_0720']
        self.assertNotIn('-630.2%', prompt)
        self.assertNotIn('full mathematical projection', prompt)
        self.assertNotIn('clipped intersection', prompt)
        self.assertEqual(float(projection.typed_value().x_min), -6.302)
        self.assertEqual(float(projection.typed_value().clipped_x_max), 0.061)
        self.assertEqual(result.plan.role('f_0720').value, 'technical')
        # Micro gaps between technical primitives are not prose.
        for fact_id in ('f_0220', 'f_0174', 'f_0187'):
            self.assertNotIn(result.plan.registry.by_id()[fact_id].fact_id, prompt)
        # No absolute world coordinates, no raw source identifiers or mojibake.
        self.assertNotIn('None', prompt)
        self.assertIsNone(re.search(r'\bX -?\d', prompt))
        self.assertIsNone(re.search(r'\bZ -?\d', prompt))
        self.assertNotIn('\ufffd', prompt)
        self.assertNotIn('fact_id', prompt)

    def test_physical_staging_and_camera_are_preserved(self):
        prompt = self.result.prompt
        self.assertIn('northern long edge of the central research workstation', prompt)
        self.assertIn('Tair 0.35 m from its western end', prompt)
        self.assertIn('Chara 0.45 m from its eastern end', prompt)
        self.assertIn('both 0.25 m back from the edge', prompt)
        self.assertIn('Tair facing east and Chara facing west', prompt)
        self.assertIn('bodies turned north', prompt)
        self.assertIn("Irma 2.02 m to Chara's anatomical left and 0.03 m behind", prompt)
        self.assertIn('Walls around Niza', prompt)
        # Camera anchors, heights and field of view per shot.
        for phrase in ('on its south side, near its east end', 'vertical field of view of 34°',
                       'vertical field of view of 60°', 'looking north-west',
                       'runs along the central research workstation long axis'):
            self.assertIn(phrase, prompt)

    def test_corrected_semantics_against_source_facts(self):
        prompt = self.result.prompt
        self.assertIn("Irma 2.02 m to Chara's anatomical left and 0.03 m behind", prompt)
        self.assertIn("Tair 0.04 m to Niza's anatomical left and 2 m ahead", prompt)
        for label in ('Дисплей Настенный', 'Микроскоп', 'Рабочие мониторы',
                      'Стол с оборудованием', 'холодильник',
                      'Вмонтированные компьютерные консоли панели на стене. (1)',
                      'Вмонтированные компьютерные консоли панели на стене. (2)'):
            self.assertIn(label.casefold(), prompt.casefold())
        self.assertNotIn('smaller units', prompt)
        self.assertNotIn('of the figure visible', prompt)
        self.assertIn('Only a sliver of Niza remains in frame, within 96%–100%', prompt)
        self.assertIn('running off the right edge', prompt)
        self.assertIn('in camera-space depth', prompt)
        self.assertIn('nearest footprint gaps', prompt)
        self.assertIn('initial frame of this shot', prompt)
        self.assertNotIn('camera moves toward the left edge of the frame', prompt)
        self.assertIn('mapped area spans', prompt)

    def test_screen_order_is_aggregated_not_pairwise(self):
        prompt = self.result.prompt
        chain = 'From screen-left to screen-right: Niza, Tair, Irma and Chara.'
        self.assertIn(chain, prompt)
        self.assertIn('Irma, then Niza and Chara (their intervals overlap), then Tair', prompt)
        self.assertIn('No left-to-right order is asserted inside an overlapping group.', prompt)
        self.assertNotIn('lies to the left of', prompt)
        self.assertNotIn('lies to the right of', prompt)

    def test_authored_performance_and_speech_are_kept_once(self):
        prompt = self.result.prompt
        self.assertIn(SPEECH, prompt)
        self.assertEqual(prompt.count(SPEECH), 1)
        self.assertIn('her folded gloved hands stay low at her waist', prompt)
        self.assertIn("Chara's head turns from the glowing artefact toward Irma", prompt)
        self.assertIn('The laboratory lights dim progressively across the ceiling panels', prompt)
        self.assertIn('Silence and breathing follow', prompt)
        self.assertNotIn('says in English:', prompt)

    def test_manifest_distinguishes_direct_aggregate_and_technical(self):
        statuses = {fact_id: status for fact_id, status, _reason, _fragment
                    in self.result.manifest.fact_status}
        self.assertEqual(len(statuses), 886)
        self.assertIn('direct', statuses.values())
        self.assertIn('aggregated', statuses.values())
        self.assertIn('technical', statuses.values())
        self.assertIn('redundant', statuses.values())
        self.assertIn(statuses['f_0720'], ('technical', 'aggregated'))
        self.assertEqual(statuses['f_0119'], 'aggregated')
        self.assertEqual(statuses['f_0225'], 'direct')
        coverage = self.result.manifest.coverage
        self.assertEqual(coverage['required_facts'], coverage['expressed_required'])
        self.assertEqual(coverage['compositional_facts'], coverage['expressed_compositional'])

    def test_aggregate_percentages_are_backed_by_screen_facts(self):
        from spatial_director.semantic_v2.ontology import Predicate
        by_id = self.result.plan.registry.by_id()
        checked = 0
        for fragment in self.result.manifest.fragments:
            facts = [by_id[item] for item in fragment.fact_ids if item in by_id]
            allowed = set()
            for fact in facts:
                if fact.predicate == Predicate.SCREEN_BOUNDS:
                    value = fact.typed_value()
                    spans = ((value.x_min, value.x_max), (value.y_min, value.y_max))
                elif fact.predicate == Predicate.PROJECTED_BOUNDS:
                    value = fact.typed_value()
                    if not value.intersects_frame:
                        continue
                    spans = ((value.clipped_x_min, value.clipped_x_max),)
                else:
                    continue
                for low, high in spans:
                    allowed.add((str(round(float(low) * 100)),
                                 str(round(float(high) * 100))))
                    allowed.add((format(round(float(low) * 100, 1), 'g'),
                                 format(round(float(high) * 100, 1), 'g')))
            for low, high in re.findall(r'(\d+(?:\.\d+)?)%–(\d+(?:\.\d+)?)%', fragment.text):
                checked += 1
                self.assertIn((low, high), allowed,
                              f'{fragment.fragment_id}: {low}%–{high}% is not a stored span')
        self.assertGreater(checked, 20)

    def test_raster_walls_are_preserved_per_shot(self):
        fragments = [f for f in self.result.manifest.fragments if f.template_id == 'background_v1']
        self.assertEqual(len(fragments), 5)
        by_id = self.result.plan.registry.by_id()
        for fragment in fragments:
            facts = [by_id[identity] for identity in fragment.fact_ids]
            walls = [f for f in facts if f.predicate.value == 'screen_bounds']
            self.assertTrue(walls)
            for wall in walls:
                visibility = [f for f in facts if f.predicate.value == 'visibility'
                              and f.subject_id == wall.subject_id and f.shot_id == wall.shot_id]
                self.assertTrue(visibility)
                self.assertEqual(visibility[0].typed_value().basis, 'raster_visible')
                self.assertEqual(visibility[0].typed_value().category, 'V')

    def test_sliver_bounds_are_positions_not_dimensions(self):
        from spatial_director.semantic_v2.realize import render_template
        text = render_template('composition_v1', {'support': None, 'objects': [], 'axis': None,
            'slivers': [{'label': 'terminal', 'span_x': '20%–40%', 'span_y': '99.7%–100%'}]})
        self.assertIn('within 20%–40% of the frame width and 99.7%–100% of its height', text)
        self.assertNotIn('spanning', text)

    def test_comfy_node(self):
        try:
            from spatial_director.h3_node import SpatialDirectorH3Compiler
        except ModuleNotFoundError as exc:
            if exc.name == 'comfy_api':
                self.skipTest('ComfyUI API unavailable')
            raise
        self.assertEqual(SpatialDirectorH3Compiler.execute(self.contract).result[0],
                         self.result.prompt)


class ArchitectureRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).parent / 'fixtures' / 'semantic_v2_lab03_20261207.json'
        cls.result = compile_contract(path.read_text(encoding='utf-8'))
        detail = cls.result.prompt.split('detailed_description:', 1)[1]
        cls.shots = re.split(r'(?=\[Shot [0-9]+\])', detail)

    def test_shot_two_walls_console_and_projection_are_traced(self):
        fragments = self.result.manifest.fragments
        background = next(f for f in fragments if f.template_id == 'background_v1'
                          and 'f_0441' in f.fact_ids)
        self.assertTrue({'f_0441', 'f_0422', 'f_0500', 'f_0409', 'f_0491',
                         'f_0466', 'f_0480'}.issubset(background.fact_ids))
        self.assertIn('<Picture 9>', background.text)
        self.assertIn('<Picture 6>', background.text)
        self.assertIn('Through the south open passage', background.text)
        self.assertIn('f_0450', background.fact_ids)
        self.assertIn('f_0482', background.fact_ids)
        composition = next(f for f in fragments if f.template_id == 'composition_v1'
                           and 'f_0448' in f.fact_ids)
        self.assertIn('99.7%–100%', composition.text)
        self.assertNotIn('transparent cylindrical containment chamber', self.shots[2].lower())

    def test_opening_and_equipment_are_selected_only_in_their_shots(self):
        self.assertIn('south open passage', self.shots[3].lower())
        self.assertIn('through the south open passage', self.shots[3].lower())
        self.assertNotIn('projected location of the south open passage', self.shots[4].lower())
        for name in ('white articulated robotic manipulator',
                     'transparent cylindrical containment chamber', 'triangular alien artefact'):
            self.assertIn(name, self.shots[4].lower())
        self.assertFalse(self.result.manifest.coverage['missing_required'])
        self.assertFalse(self.result.manifest.coverage['missing_compositional'])



class OpeningGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).parent / 'fixtures' / 'semantic_v2_lab03_20261207.json'
        cls.result = compile_contract(path.read_text(encoding='utf-8'))
        cls.registry = cls.result.plan.registry
        cls.by_id = cls.registry.by_id()
        cls.camera = cls.by_id['f_0385'].typed_value()
        cls.opening = cls.registry.entity_map()['obj_d08e4aaf866b']
        cls.bounds = cls.by_id['f_0480'].typed_value()
        cls.depth = cls.by_id['f_0482'].typed_value()

    def test_surface_in_front_of_opening_is_not_seen_through_it(self):
        from dataclasses import replace
        from decimal import Decimal
        from spatial_director.semantic_v2.realize import _through_opening
        self.assertTrue(_through_opening(self.camera, self.opening, self.bounds, self.depth, 16/9))
        self.assertFalse(_through_opening(self.camera, self.opening, self.bounds,
                                         replace(self.depth, near_m=Decimal('1')), 16/9))
        self.assertFalse(_through_opening(self.camera, self.opening, self.bounds,
                                         replace(self.depth, near_m=None), 16/9))

    def test_camera_in_opening_does_not_assert_a_view_through_it(self):
        from spatial_director.semantic_v2.realize import _through_opening
        shot_camera = next(f.typed_value() for f in self.registry.facts
                           if f.shot_id == 'shot_04' and f.predicate.value == 'camera_relation')
        self.assertFalse(_through_opening(shot_camera, self.opening, self.bounds, self.depth, 16/9))

    def test_fully_occluded_background_is_not_reported_through_opening(self):
        from dataclasses import replace
        from spatial_director.semantic_v2.planner import plan_facts
        from spatial_director.semantic_v2.realize import Realizer
        facts = tuple(replace(f, value=replace(f.value, category='H', basis='occluded'))
                      if f.shot_id == 'shot_02' and f.predicate.value == 'visibility'
                      and f.subject_id in ('obj_a4a3e0494d81', 'obj_48b3a4685143') else f
                      for f in self.registry.facts)
        realizer = Realizer(plan_facts(replace(self.registry, facts=facts)))
        realizer._background('shot_02')
        self.assertNotIn('Through the south open passage', realizer.fragments[0].text)



if __name__ == '__main__':
    unittest.main()
