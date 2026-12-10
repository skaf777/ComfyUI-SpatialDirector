"""Semantic content selection and aggregation regressions.

The tests build typed facts directly.  Expected sentences are written literally
and are never produced by the realizer under test.
"""
import re
import math
import unittest
from decimal import Decimal

from spatial_director.semantic_v2.facts import (
    CameraRelationValue, DistanceValue, EntityRecord, Fact, FactRegistry, IdentityValue,
    OrientationValue, PositionValue, ProjectedBoundsValue, RelativePositionValue,
    ScreenAreaValue, ScreenBoundsValue, ScreenOrderValue, ScreenOverlapValue, ShotRecord,
    SupportValue, VisibilityValue, d, frame_intersection)
from spatial_director.semantic_v2.manifest import build_manifest
from spatial_director.semantic_v2.ontology import (Certainty, CoordinateFrame, Predicate,
                                                   Source, TemporalScope)
from spatial_director.semantic_v2.planner import plan_facts
from spatial_director.semantic_v2.realize import Realizer


def E(identity, label, kind='object', picture=None, present=True, x=0, z=0, w=1, depth=1, h=1,
      yaw=0, shape='box'):
    return EntityRecord(identity, label, label, kind, picture, present, d(x), d(0), d(z), d(w),
                        d(depth), d(h), d(yaw), shape)


def S(shot_id='s1', index=0, start=0, end=4):
    return ShotRecord(shot_id, index, d(start), d(end), 'metric', 'rendered', d(0), d(0), d(-2),
                      d(0), d(1), d(2), d(40), ())


def F(fid, predicate, subject, value, *, object_id=None, shot='s1', frame=CoordinateFrame.SCREEN,
      scope=TemporalScope.SHOT, source=Source.RENDERED, certainty=Certainty.RASTER_CONFIRMED,
      measurement=''):
    return Fact(fid, predicate, subject, object_id, value, frame, scope, source, certainty,
                None, shot, d(0), d(0), measurement)


def camera():
    return F('f_9000', Predicate.CAMERA, 'camera',
             CameraRelationValue('s1', d(0), d(1.6), d(-2), d(0), d(1.2), d(2), 'north', d(40),
                                 'metric', None, None, None, None, None, None, None, None, None,
                                 None, None, None, None, None),
             frame=CoordinateFrame.CAMERA, source=Source.GEOMETRY, certainty=Certainty.RESOLVED)


def R(entities, facts, author='', shots=None, speech=()):
    facts = tuple(facts)
    if not any(fact.predicate == Predicate.CAMERA for fact in facts):
        facts = facts + (camera(),)
    return FactRegistry(tuple(entities), tuple(shots or (S(),)), facts, tuple(speech), author,
                        d(4), d(24), '16:9', (), ())


def identity(fid, subject, name, kind='character', picture=1):
    return F(fid, Predicate.IDENTITY, subject,
             IdentityValue(name, name, kind, picture, True), frame=CoordinateFrame.CATEGORICAL,
             scope=TemporalScope.WHOLE_TAKE, source=Source.REFERENCE,
             certainty=Certainty.REPORTED)


def position(fid, subject, x, z, w=.5, depth=.4, h=1.7):
    return F(fid, Predicate.POSITION, subject,
             PositionValue(d(x), d(0), d(z), d(w), d(depth), d(h), d(0), 'box'),
             frame=CoordinateFrame.WORLD, scope=TemporalScope.WHOLE_TAKE,
             source=Source.GEOMETRY, certainty=Certainty.RESOLVED)


def bounds(fid, subject, x0, x1, y0=.2, y1=.9, area=10):
    return F(fid, Predicate.SCREEN_BOUNDS, subject,
             ScreenBoundsValue(d(x0), d(x1), d(y0), d(y1), 'visible', d(area), 'centre', 'centre'))


def area(fid, subject, value=10):
    return F(fid, Predicate.SCREEN_AREA, subject, ScreenAreaValue(d(value), d(100), 'raster_pixels'))


def visibility(fid, subject, category='V'):
    return F(fid, Predicate.VISIBILITY, subject,
             VisibilityValue(category, 'raster_visible', 'visible', None))


def station(fid, subject, parent, fraction, end_distance, end='west', side='north'):
    return F(fid, Predicate.RELATIVE_POSITION, subject,
             RelativePositionValue('station', parent, side, '-z', d(fraction), d(end_distance),
                                   end, None, 'base point to long edge', negative_end='west',
                                   positive_end='east'),
             object_id=parent, frame=CoordinateFrame.ENTITY_LOCAL,
             scope=TemporalScope.WHOLE_TAKE, source=Source.GEOMETRY,
             certainty=Certainty.RESOLVED)


def edge(fid, subject, parent, value=.25):
    return F(fid, Predicate.DISTANCE, subject,
             DistanceValue(d(value), 'base_point_to_footprint', 'long_edge', None),
             object_id=parent, frame=CoordinateFrame.ENTITY_LOCAL,
             scope=TemporalScope.WHOLE_TAKE, source=Source.GEOMETRY,
             certainty=Certainty.RESOLVED)


def orientation(fid, subject, body, facing=None, relation=None, separated=False):
    return F(fid, Predicate.ORIENTATION, subject,
             OrientationValue(body, d(0), facing, relation, None, separated),
             frame=CoordinateFrame.WORLD, scope=TemporalScope.WHOLE_TAKE,
             source=Source.GEOMETRY, certainty=Certainty.RESOLVED)


def pair(fid_rel, fid_dist, first, second, distance):
    return [
        F(fid_rel, Predicate.RELATIVE_POSITION, first,
          RelativePositionValue('nearest_character', second, None, 'left', None, None, None,
                                None, 'anatomical centre offset', local_forward='ahead',
                                local_left_m=d(0.1), local_forward_m=d(distance)),
          object_id=second, frame=CoordinateFrame.ANATOMICAL,
          scope=TemporalScope.WHOLE_TAKE, source=Source.GEOMETRY,
          certainty=Certainty.RESOLVED),
        F(fid_dist, Predicate.DISTANCE, first,
          DistanceValue(d(distance), 'centre_to_centre', 'nearest_character', None),
          object_id=second, frame=CoordinateFrame.ANATOMICAL,
          scope=TemporalScope.WHOLE_TAKE, source=Source.GEOMETRY,
          certainty=Certainty.RESOLVED)]


def render(registry):
    plan = plan_facts(registry)
    realization = Realizer(plan).realize()
    return '\n'.join(fragment.text for fragment in realization.fragments), plan, realization


def stage_two_characters(along=True):
    table = E('table', 'Work table', x=0, z=3, w=3, depth=.8, h=.9)
    first = E('a', 'A', kind='character', picture=1, x=-1, z=3.4)
    second = E('b', 'B', kind='character', picture=2, x=1, z=3.4)
    facts = [
        identity('f_0001', 'a', 'A', picture=1), identity('f_0002', 'b', 'B', picture=2),
        position('f_0003', 'table', 0, 3, 3, .8, .9),
        position('f_0004', 'a', -1, 3.4), position('f_0005', 'b', 1, 3.4),
        station('f_0006', 'a', 'table', .1, .35, 'west', 'north'),
        station('f_0007', 'b', 'table', .9, .35, 'east', 'north'),
        edge('f_0008', 'a', 'table'), edge('f_0009', 'b', 'table'),
        orientation('f_0010', 'a', 'east', 'b', 'along', False),
        orientation('f_0011', 'b', 'west', 'a', 'along', False),
        *pair('f_0012', 'f_0013', 'a', 'b', 2.0),
    ]
    return R([table, first, second], facts)


class CharacterAggregationTests(unittest.TestCase):
    def test_two_characters_on_one_side_share_one_sentence(self):
        text, _, _ = render(stage_two_characters())
        self.assertEqual(text.count('stands along') + text.count('stand along'), 1)
        self.assertIn('A and B stand along the northern long edge of the work table', text)
        self.assertIn('A 0.35 m from its western end and B 0.35 m from its eastern end', text)
        self.assertIn('both 0.25 m back from the edge', text)
        self.assertIn('They face each other along the worktop, A facing east and B facing west',
                      text)
        self.assertIn('A and B stand 2 m apart', text)
        self.assertIn('B 0.1 m to A\'s anatomical left and 2 m ahead', text)

    def test_directed_pairs_preserve_reference_and_side_for_rotations_and_order(self):
        for angle in (0, 90, 180, 37):
            for reverse in (False, True):
                with self.subTest(angle=angle, reverse=reverse):
                    # A is the anatomical reference; B's offsets change with A's orientation.
                    left = math.cos(math.radians(angle))
                    forward = math.sin(math.radians(angle))
                    side = 'left' if left > 1e-9 else 'right' if left < -1e-9 else 'level'
                    direction = 'ahead' if forward > 1e-9 else 'behind' if forward < -1e-9 else 'level'
                    rel = F('r', Predicate.RELATIVE_POSITION, 'a',
                            RelativePositionValue('nearest_character', 'b', None, side, None, None,
                                                  None, None, 'anatomical centre offset',
                                                  local_forward=direction, local_left_m=d(left),
                                                  local_forward_m=d(forward)),
                            object_id='b', frame=CoordinateFrame.ANATOMICAL,
                            scope=TemporalScope.WHOLE_TAKE, source=Source.GEOMETRY,
                            certainty=Certainty.RESOLVED)
                    dist = pair('unused', 'dist', 'a', 'b', 1)[1]
                    entities = [E('a', 'A', 'character'), E('b', 'B', 'character')]
                    if reverse:
                        entities.reverse()
                    text, _, _ = render(R(entities, [rel, dist]))
                    self.assertIn('A and B stand 1 m apart', text)
                    if side != 'level':
                        self.assertIn("B " + ('1' if angle in (0, 180) else '0.8') +
                                      " m to A's anatomical " + side, text)
                    if direction != 'level':
                        self.assertIn(direction, text)

    def test_same_direction_group_is_not_described_as_facing_each_other(self):
        registry = stage_two_characters()
        facts = []
        for fact in registry.facts:
            if fact.fact_id in ('f_0010', 'f_0011'):
                value = fact.typed_value()
                facts.append(F(fact.fact_id, fact.predicate, fact.subject_id,
                               OrientationValue('north', value.yaw_deg, None,
                                                'worktop', None, True),
                               frame=CoordinateFrame.WORLD, scope=TemporalScope.WHOLE_TAKE,
                               source=Source.GEOMETRY, certainty=Certainty.RESOLVED))
            else:
                facts.append(fact)
        text, _, _ = render(R(registry.entities, facts))
        self.assertNotIn('face each other', text)
        self.assertIn('Both face the work table, bodies turned north', text)


class ScreenAggregationTests(unittest.TestCase):
    def chain(self, order):
        entities = [E(name.lower(), name, kind='character', picture=index + 1)
                    for index, name in enumerate(('A', 'B', 'C', 'D'))]
        facts = []
        for index, name in enumerate(('A', 'B', 'C', 'D')):
            facts.append(identity(f'f_id{index}', name.lower(), name, picture=index + 1))
            left = .05 + index * .22
            facts.append(bounds(f'f_b{index}', name.lower(), left, left + .18, area=10))
            facts.append(area(f'f_a{index}', name.lower(), 10))
            facts.append(visibility(f'f_v{index}', name.lower()))
        for first, second, fid in order:
            facts.append(F(fid, Predicate.SCREEN_ORDER, first,
                           ScreenOrderValue('left_of', second, 'horizontal'),
                           object_id=second, certainty=Certainty.SAMPLED))
        return render(R(entities, facts))[0]

    def test_disjoint_intervals_become_one_chain(self):
        text = self.chain([('a', 'b', 'f_o1'), ('a', 'c', 'f_o2'), ('a', 'd', 'f_o3'),
                           ('b', 'c', 'f_o4'), ('b', 'd', 'f_o5'), ('c', 'd', 'f_o6')])
        self.assertIn('From screen-left to screen-right: A, B, C and D.', text)
        self.assertNotIn('lies to the left of', text)

    def test_one_overlap_breaks_the_chain_without_a_false_order(self):
        text = self.chain([('a', 'b', 'f_o1'), ('a', 'c', 'f_o2'), ('a', 'd', 'f_o3'),
                           ('b', 'd', 'f_o5'), ('c', 'd', 'f_o6')])
        self.assertIn('A, then B and C (their intervals overlap), then D', text)
        self.assertIn('No left-to-right order is asserted inside an overlapping group.', text)


class ArchitectureAggregationTests(unittest.TestCase):
    def test_equipment_is_grouped_by_slot_not_listed_with_coordinates(self):
        table = E('table', 'Work table', x=0, z=3, w=4, depth=1, h=.9)
        left = E('left', 'Manipulator', x=-1.5, z=3, w=.4, depth=.4, h=1.2)
        middle = E('middle', 'Chamber', x=0, z=3, w=.6, depth=.6, h=.8)
        right = E('right', 'Scanner', x=1.5, z=3, w=.4, depth=.4, h=.3)
        facts = [
            identity('f_0001', 'table', 'Work table', kind='object'),
            position('f_0002', 'table', 0, 3, 4, 1, .9),
            orientation('f_0003', 'table', 'east'),
            *[identity(f'f_10{index}', name, name, kind='object')
              for index, name in enumerate(('left', 'middle', 'right'))],
            *[position(f'f_20{index}', name, x, 3, w, w, h)
              for index, (name, x, w, h) in enumerate((('left', -1.5, .4, 1.2),
                                                        ('middle', 0, .6, .8),
                                                        ('right', 1.5, .4, .3)))],
            F('f_0301', Predicate.SUPPORT, 'left',
              SupportValue('table', 'supported_on_top', d(.05)), object_id='table',
              frame=CoordinateFrame.WORLD, scope=TemporalScope.WHOLE_TAKE,
              source=Source.GEOMETRY, certainty=Certainty.RESOLVED),
            F('f_0302', Predicate.SUPPORT, 'middle',
              SupportValue('table', 'supported_on_top', d(.05)), object_id='table',
              frame=CoordinateFrame.WORLD, scope=TemporalScope.WHOLE_TAKE,
              source=Source.GEOMETRY, certainty=Certainty.RESOLVED),
            F('f_0303', Predicate.SUPPORT, 'right',
              SupportValue('table', 'supported_on_top', d(.05)), object_id='table',
              frame=CoordinateFrame.WORLD, scope=TemporalScope.WHOLE_TAKE,
              source=Source.GEOMETRY, certainty=Certainty.RESOLVED),
        ]
        registry = R([table, left, middle, right], facts)
        # A station makes the worktop the primary support.
        person = E('person', 'Person', kind='character', picture=1, x=0, z=3.5)
        facts = list(registry.facts) + [
            identity('f_0400', 'person', 'Person', picture=1),
            position('f_0401', 'person', 0, 3.5),
            station('f_0402', 'person', 'table', .5, .3, 'west', 'south'),
            edge('f_0403', 'person', 'table'),
            orientation('f_0404', 'person', 'north', None, 'worktop', True),
        ]
        text, _, plan = render(R(registry.entities + (person,), facts))
        self.assertIn('measures 4 m east–west by 1 m north–south', text)
        self.assertIn('Its western end carries the manipulator', text)
        self.assertIn('its centre carries the chamber', text)
        self.assertIn('its eastern end carries the scanner', text)
        self.assertNotIn('centre is at X', text)


class SelectionTests(unittest.TestCase):
    def test_projection_and_micro_gap_are_technical(self):
        crate = E('crate', 'Crate', x=1, z=1, w=.2, depth=.2, h=.2)
        holder = E('holder', 'Holder', x=1, z=1, w=.6, depth=.6, h=.4)
        intersection = frame_intersection(d(-6.302), d(.061), d(-2.846), d(5.607))
        facts = [
            identity('f_0001', 'crate', 'Crate', kind='object'),
            F('f_0002', Predicate.PROJECTED_BOUNDS, 'crate',
              ProjectedBoundsValue(d(-6.302), d(.061), d(-2.846), d(5.607),
                                   intersection.clipped_x_min, intersection.clipped_x_max,
                                   intersection.clipped_y_min, intersection.clipped_y_max,
                                   intersection.intersects, intersection.fully_inside,
                                   intersection.fully_outside, intersection.edges,
                                   'mathematical_projection'),
              source=Source.RENDERED, certainty=Certainty.PROJECTED),
            F('f_0003', Predicate.RELATIVE_POSITION, 'crate',
              RelativePositionValue('near_wall', 'holder', None, None, None, d(.028), None,
                                    None, 'nearest wall footprint'),
              object_id='holder', frame=CoordinateFrame.WORLD,
              scope=TemporalScope.WHOLE_TAKE, source=Source.GEOMETRY,
              certainty=Certainty.RESOLVED),
            F('f_0004', Predicate.DISTANCE, 'crate',
              DistanceValue(d(.028), 'footprint_gap', 'wall', None), object_id='holder',
              frame=CoordinateFrame.WORLD, scope=TemporalScope.WHOLE_TAKE,
              source=Source.GEOMETRY, certainty=Certainty.RESOLVED),
            identity('f_0005', 'holder', 'Holder', kind='object'),
        ]
        text, plan, _ = render(R([crate, holder], facts))
        self.assertEqual(plan.role('f_0002').value, 'technical')
        self.assertEqual(plan.role('f_0004').value, 'technical')
        self.assertNotIn('mathematical projection', text)
        self.assertNotIn('0.028', text)

    def test_manifest_records_one_status_for_every_fact(self):
        text, plan, realization = render(stage_two_characters())
        manifest = build_manifest(realization.fragments, plan)
        statuses = {fact_id: status for fact_id, status, _reason, _fragment
                    in manifest.fact_status}
        self.assertEqual(set(statuses), {fact.fact_id for fact in plan.registry.facts})
        self.assertEqual(statuses['f_0006'], 'aggregated')
        self.assertEqual(statuses['f_0013'], 'aggregated')
        self.assertEqual(manifest.coverage['missing_required'], [])
        self.assertGreater(manifest.coverage['direct'], 0)

    def test_aggregate_numbers_are_backed_by_its_facts(self):
        text, _, realization = render(stage_two_characters())
        by_id = {fact.fact_id: fact for fact in plan_facts(stage_two_characters()).registry.facts}
        for fragment in realization.fragments:
            facts = [by_id[item] for item in fragment.fact_ids if item in by_id]
            allowed = set()
            for fact in facts:
                for value in vars(fact.typed_value()).values():
                    if isinstance(value, Decimal):
                        allowed.add(str(round(float(value), 2)).rstrip('0').rstrip('.'))
                        allowed.add(str(round(float(value), 1)).rstrip('0').rstrip('.'))
            for number in re.findall(r'(\d+(?:\.\d+)?) m\b', fragment.text):
                self.assertIn(number, allowed, f'{fragment.fragment_id}: {number} m')


class UniversalityTests(unittest.TestCase):
    def test_open_space_without_walls_or_support(self):
        entities = [E('a', 'A', kind='character', picture=1, x=-2, z=5),
                    E('b', 'B', kind='character', picture=2, x=2, z=5)]
        facts = [
            identity('f_0001', 'a', 'A', picture=1), identity('f_0002', 'b', 'B', picture=2),
            position('f_0003', 'a', -2, 5), position('f_0004', 'b', 2, 5),
            orientation('f_0005', 'a', 'east'), orientation('f_0006', 'b', 'west'),
            bounds('f_0010', 'a', .1, .3), area('f_0011', 'a', 10), visibility('f_0012', 'a'),
            bounds('f_0020', 'b', .7, .9), area('f_0021', 'b', 10), visibility('f_0022', 'b'),
        ]
        text, plan, _ = render(R(entities, facts))
        self.assertIn('A stands at X -2, Z 5 m, with the body facing east', text)
        self.assertNotIn('wall', text)
        self.assertNotIn('worktop', text)
        self.assertEqual(plan.coverage()['critical'], 11)

    def test_arbitrary_character_count_and_names(self):
        names = ['Zed', 'Yara', 'Xena', 'Wade', 'Vera', 'Ugo']
        entities, facts = [], []
        for index, name in enumerate(names):
            identity_name = name.lower()
            entities.append(E(identity_name, name, kind='character', picture=index + 1))
            facts += [identity(f'f_id{index}', identity_name, name, picture=index + 1),
                      bounds(f'f_b{index}', identity_name, .05 + index * .15,
                             .15 + index * .15, area=8),
                      area(f'f_a{index}', identity_name, 8),
                      visibility(f'f_v{index}', identity_name)]
            if index:
                facts.append(F(f'f_o{index}', Predicate.SCREEN_ORDER, names[index - 1].lower(),
                               ScreenOrderValue('left_of', identity_name, 'horizontal'),
                               object_id=identity_name, certainty=Certainty.SAMPLED))
        text, _, _ = render(R(entities, facts))
        self.assertIn('From screen-left to screen-right: ' + ', '.join(names[:-1]) +
                      ' and ' + names[-1] + '.', text)


class AuthoredDirectionTests(unittest.TestCase):
    AUTHOR = (
        '[SCENE LOCK]\nA plain room.\n\n'
        '<Picture 1>: A, grey coat.\n\n'
        '[TAKE PROMPT]\n\n'
        'A short take where A speaks.\n\n'
        'Shot 1 | 00:00.000–00:04.000 | wide | A raises one hand and says in English: '
        '"Is it safe?" — speech 00:00.000–00:02.000. She lowers the hand.\n')

    def test_direction_is_kept_and_speech_is_not_duplicated(self):
        from spatial_director.semantic_v2.author import take_directions
        entities = [E('a', 'A', kind='character', picture=1, x=0, z=1)]
        facts = [identity('f_0001', 'a', 'A', picture=1), position('f_0002', 'a', 0, 1),
                 orientation('f_0003', 'a', 'north'),
                 bounds('f_0010', 'a', .2, .6), area('f_0011', 'a', 20),
                 visibility('f_0012', 'a')]
        registry = R(entities, facts, author=self.AUTHOR)
        directions = take_directions(registry)
        self.assertEqual(directions['summary'], 'A short take where A speaks.')
        self.assertEqual(directions['shots'][0]['number'], 1)
        self.assertIn('raises one hand', directions['shots'][0]['direction'])


if __name__ == '__main__':
    unittest.main()
