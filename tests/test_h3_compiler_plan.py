import unittest
from pathlib import Path
from spatial_director.h3_compiler import parse_v4
from spatial_director.h3_compiler.plan import plan_spatial
from spatial_director.h3_compiler.realize import realize_stations, realize_world_groups, realize_spatial


class StationPlanningTests(unittest.TestCase):
    def test_groups_follow_relations_and_keep_evidence(self):
        path = Path(__file__).parent / 'fixtures' / 'h3' / 'D04_semantic_input.txt'
        facts = parse_v4(path.read_text(encoding='utf-8-sig'))
        plan = plan_spatial(facts)
        labels = {entity.source_id: entity.name for entity in facts.entities}
        clauses = realize_stations(plan, labels)
        north = next(c for c in clauses if 'northern long edge' in c.text)
        south = next(c for c in clauses if 'southern long edge' in c.text)
        self.assertIn('Tair and Chara face each other', north.text)
        self.assertNotIn('face each other', south.text)
        self.assertTrue(north.fact_ids)
        self.assertTrue(plan.limitations)

    def test_world_order_and_bounding_relations_do_not_claim_attachment(self):
        path = Path(__file__).parent / 'fixtures' / 'h3' / 'D04_semantic_input.txt'
        facts = parse_v4(path.read_text(encoding='utf-8-sig'))
        labels = {entity.source_id: entity.name for entity in facts.entities}
        clauses = realize_world_groups(plan_spatial(facts), labels)
        text = next(c.text for c in clauses if 'Along Central research workstation, from west to east' in c.text)
        self.assertIn('White articulated robotic manipulator', text)
        self.assertIn('Transparent cylindrical containment chamber', text)
        self.assertLess(text.index('Analysis terminal'), text.index('Automated sample scanner'))
        self.assertIn('positioned above', text)
        self.assertNotIn('mounted', text)

    def test_proxy_objects_keep_evidence_type_and_centre_depth(self):
        path = Path(__file__).parent / 'fixtures' / 'h3' / 'D04_semantic_input.txt'
        facts = parse_v4(path.read_text(encoding='utf-8-sig'))
        labels = {entity.source_id: entity.name for entity in facts.entities}
        blocks = realize_spatial(plan_spatial(facts), labels)
        proxy = next(c for c in blocks.clauses if c.scope == 'shot_01' and 'possible position' in c.text)
        self.assertIn('Transparent cylindrical containment chamber', proxy.text)
        self.assertIn('centre is 4.09 m deep along the viewing direction', proxy.text)
        self.assertNotIn('raster-confirmed', proxy.text)

    def test_wall_gap_and_axis_use_reported_measurement(self):
        path = Path(__file__).parent / 'fixtures' / 'h3' / 'D04_semantic_input.txt'
        facts = parse_v4(path.read_text(encoding='utf-8-sig'))
        labels = {entity.source_id: entity.name for entity in facts.entities}
        clauses = realize_spatial(plan_spatial(facts), labels).clauses
        pair = next(c.text for c in clauses if '12.71 m' in c.text and 'parallel' in c.text)
        self.assertIn('nearest outlines', pair)
        self.assertIn('within 10 degrees', pair)

    def test_projected_axis_and_equipment_share_anchor_group(self):
        path = Path(__file__).parent / 'fixtures' / 'h3' / 'D04_semantic_input.txt'
        facts = parse_v4(path.read_text(encoding='utf-8-sig'))
        labels = {entity.source_id: entity.name for entity in facts.entities}
        blocks = realize_spatial(plan_spatial(facts), labels)
        first = next(c for c in blocks.clauses if c.scope == 'shot_01' and 'projected long axis of Central research workstation' in c.text)
        self.assertIn('73% across and 61% down toward screen-left', first.text)
        self.assertIn('36% across and 53% down', first.text)
        self.assertIn('White articulated robotic manipulator', first.text)
        self.assertIn('Transparent cylindrical containment chamber', first.text)
        close = next(c for c in blocks.clauses if c.scope == 'shot_02' and 'projected long axis of Central research workstation' in c.text)
        self.assertIn('lies outside the image', close.text)
        third = next(c for c in blocks.clauses if c.scope == 'shot_03' and 'projected long axis of Central research workstation' in c.text)
        self.assertIn('0% across and 72% down', third.text)
        self.assertIn('screen-right', third.text)
