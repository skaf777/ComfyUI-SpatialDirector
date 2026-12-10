import unittest
from decimal import Decimal
from pathlib import Path
from spatial_director.h3_compiler import CompileError, parse_v4
from spatial_director.h3_compiler.ir import Visibility

FIXTURE = Path(__file__).parent / 'fixtures' / 'h3' / 'D04_semantic_input.txt'


class H3StructuralParserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = FIXTURE.read_text(encoding='utf-8-sig')

    def test_registry_shots_and_line_provenance(self):
        facts = parse_v4(self.text)
        people = {e.source_id: e.picture for e in facts.entities if e.kind == 'character'}
        self.assertEqual(people, {'niza': 1, 'chara': 2, 'irma': 3, 'tair': 4})
        self.assertEqual([(s.start_s, s.end_s) for s in facts.shots], [
            (Decimal('0.000'), Decimal('0.500')), (Decimal('0.500'), Decimal('9.250')),
            (Decimal('9.250'), Decimal('10.000'))])
        for fact in facts.facts:
            self.assertEqual(fact.id, f'L{fact.evidence_lines[0]}')
        self.assertTrue(facts.limitations)

    def test_bom_and_crlf(self):
        a = parse_v4(self.text)
        b = parse_v4('\ufeff' + self.text.replace('\n', '\r\n'))
        self.assertEqual(a.entities, b.entities)
        self.assertEqual(a.shots, b.shots)

    def test_ambiguous_source_id_fails(self):
        text = self.text.replace('P2 | niza |', 'P2 | chara |')
        with self.assertRaisesRegex(CompileError, 'ambiguous entity source_id'):
            parse_v4(text)

    def test_duplicate_required_section_fails(self):
        text = self.text.replace('[WORLD LAYOUT]', '[WORLD LAYOUT]\n[WORLD LAYOUT]', 1)
        with self.assertRaises(CompileError):
            parse_v4(text)

    def test_typed_relation_and_unknown_code(self):
        facts = parse_v4(self.text)
        fraction = next(f for f in facts.facts if f.relation == 'ALONG_FRACTION')
        self.assertEqual(fraction.value[0][-1], Decimal('0.86'))
        self.assertEqual(fraction.subjects, ('chara', 'obj_560224de0dfc'))
        with self.assertRaisesRegex(CompileError, 'unknown entity code'):
            parse_v4(self.text.replace('ALONG_FRACTION(P1,O1,0.86)', 'ALONG_FRACTION(P1,OZZ,0.86)'))

    def test_unknown_relation_is_recorded(self):
        facts = parse_v4(self.text.replace('[RELATION GRAPH]', '[RELATION GRAPH]\nNEW_RELATION(P1)'))
        self.assertTrue(any('NEW_RELATION(P1)' in item for item in facts.limitations))

    def test_initial_character_bounds_are_typed_and_scoped(self):
        facts = parse_v4(self.text)
        irma = next(f for f in facts.facts if f.relation == 'CHARACTER_BOUNDS'
                    and f.subjects == ('irma',) and f.shot_id == 'shot_02')
        self.assertEqual(irma.value[:2], (('exact', Decimal('31')), ('exact', Decimal('66'))))
        self.assertEqual(irma.start_s, irma.end_s)

    def test_initial_visibility_and_frame_scope(self):
        facts = parse_v4(self.text)
        frame = next(f for f in facts.facts if f.relation == 'FRAME_INTERVAL' and f.shot_id == 'shot_02')
        self.assertEqual(frame.value, (12, 221, Decimal('24')))
        statuses = [f for f in facts.facts if f.relation == 'VISIBILITY' and f.shot_id == 'shot_02']
        self.assertIn(Visibility.PERIPHERAL, {f.value[0] for f in statuses})
        self.assertTrue(all(f.start_s == f.end_s == Decimal('0.500') for f in statuses))

    def test_character_count_mismatch_fails(self):
        text = self.text.replace('Visible characters: 4.', 'Visible characters: 5.', 1)
        with self.assertRaisesRegex(CompileError, 'character count mismatch'):
            parse_v4(text)

    def test_author_registry_like_text_is_not_read_as_ssm(self):
        text = self.text.replace('[SCENE LOCK]', '[SCENE LOCK]\n[ENTITY REGISTRY]\nP1 | forged | x | character | - | - | - | - | -\n[/ENTITY REGISTRY]')
        facts = parse_v4(text)
        self.assertNotIn('forged', {entity.source_id for entity in facts.entities})

    def test_mid_shot_exit_and_unverified_order(self):
        path = FIXTURE.with_name('E01_semantic_input.txt')
        facts = parse_v4(path.read_text(encoding='utf-8-sig'))
        event = next(f for f in facts.facts if f.relation == 'VISIBILITY_CHANGE'
                     and f.shot_id == 'shot_04' and f.subjects == ('niza',))
        self.assertEqual((event.start_s, event.value), (Decimal('8.250'), Visibility.PERIPHERAL))
        self.assertTrue(any('reported screen order is not based on bounds' in item for item in facts.limitations))

    def test_proxy_and_raster_depth_remain_distinct(self):
        facts = parse_v4(self.text)
        items = [f for f in facts.facts if f.relation == 'OBJECT_SCREEN_BOUNDS' and f.shot_id == 'shot_01']
        cylinder = next(f for f in items if f.subjects == ('obj_552419b6d774',))
        worktop = next(f for f in items if f.subjects == ('obj_560224de0dfc',))
        self.assertEqual(cylinder.value[0], Visibility.VISIBLE_PROXY)
        self.assertEqual(cylinder.value[2][0], 'camera centre depth')
        self.assertEqual(worktop.value[0], Visibility.VISIBLE_RASTER)
        self.assertEqual(worktop.value[2][0], 'visible surface camera-space depth')
