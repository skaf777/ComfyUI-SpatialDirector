"""Deterministic regression and metamorphic tests for Semantic Compiler V2.0.

These tests build typed facts directly.  Expected values are written literally
in the test and are never produced by the realizer under test.
"""
import copy
import json
import random
import unittest
from decimal import Decimal

from spatial_director.semantic_v2.facts import (
    CameraRelationValue, CameraViewValue, DepthValue, DistanceValue, EntityRecord, EventValue,
    Fact, FactRegistry, IdentityValue, OcclusionValue, OrientationValue, PositionValue,
    ProjectedBoundsValue, ReferenceValue, RelativePositionValue, ScreenAreaValue,
    ScreenAxisValue, ScreenBoundsValue, ScreenOrderValue, ScreenOverlapValue, ShotRecord,
    VisibilityValue, d, frame_intersection)
from spatial_director.semantic_v2.manifest import build_manifest, verify_manifest
from spatial_director.semantic_v2.ontology import Certainty, CoordinateFrame, Predicate, Source, TemporalScope
from spatial_director.semantic_v2.planner import plan_facts
from spatial_director.semantic_v2.realize import (ClaimError, Realizer, audit_claims,
                                                  render_template)
from spatial_director.semantic_v2.validator import validate


def E(identity, label, kind='object', picture=None, present=True, x=0, z=0, w=1, depth=1, h=1,
      yaw=0, shape='box'):
    return EntityRecord(identity, label, label, kind, picture, present, d(x), d(0), d(z), d(w),
                        d(depth), d(h), d(yaw), shape)


def S(shot_id='s1', index=0, start=0, end=4, mode='metric', x=0, z=-2, tx=0, tz=2, fov=40):
    return ShotRecord(shot_id, index, d(start), d(end), mode, 'rendered', d(x), d(0), d(z),
                      d(tx), d(1), d(tz), d(fov), ())


def F(fid, predicate, subject, value, *, object_id=None, shot='s1', start=0, end=0,
      frame=CoordinateFrame.SCREEN, scope=TemporalScope.SHOT, source=Source.RENDERED,
      certainty=Certainty.RASTER_CONFIRMED, unit=None, measurement=''):
    return Fact(fid, predicate, subject, object_id, value, frame, scope, source, certainty,
                unit, shot, d(start), d(end), measurement)


def R(entities, facts, shots=None, speech=(), author='', diagnostics=()):
    shots = tuple(shots or (S(),))
    facts = tuple(facts)
    if not any(fact.predicate == Predicate.CAMERA for fact in facts):
        facts = facts + (F('f_9000', Predicate.CAMERA, 'camera',
                           CameraRelationValue(
                               shot_id='s1', x_m=d(0), y_m=d(1.6), z_m=d(-2),
                               target_x_m=d(0), target_y_m=d(1.2), target_z_m=d(3),
                               direction_world='north', fov_y_deg=d(40), kind='metric',
                               anchor_id=None, anchor_side=None, anchor_end=None,
                               anchor_distance_m=None, above_top_m=None, subject_id=None,
                               subject_side=None, subject_angle=None, subject_offset_deg=None,
                               eye_distance_m=None, eye_offset_m=None, axis_relation=None,
                               axis_angle_deg=None, correction_m=None),
                           frame=CoordinateFrame.CAMERA, source=Source.GEOMETRY,
                           certainty=Certainty.RESOLVED),)
    return FactRegistry(tuple(entities), shots, facts, tuple(speech),
                        author, d(4), d(24), '16:9', tuple(diagnostics), ())


def basic_facts(identity='table', label='Work table', area=30):
    return [
        F('f_0001', Predicate.IDENTITY, identity,
          IdentityValue(label, label, 'object', None, True), frame=CoordinateFrame.CATEGORICAL,
          scope=TemporalScope.WHOLE_TAKE, source=Source.REFERENCE, certainty=Certainty.REPORTED),
        F('f_0002', Predicate.POSITION, identity,
          PositionValue(d(0), d(0), d(3), d(3), d(0.8), d(0.9), d(0), 'box'),
          frame=CoordinateFrame.WORLD, scope=TemporalScope.WHOLE_TAKE, source=Source.GEOMETRY,
          certainty=Certainty.RESOLVED),
        F('f_0003', Predicate.SCREEN_BOUNDS, identity,
          ScreenBoundsValue(d(.98), d(1), d(.97), d(1), 'visible', d(area), 'right', 'bottom')),
        F('f_0004', Predicate.SCREEN_AREA, identity,
          ScreenAreaValue(d(area), d(100), 'raster_pixels')),
        F('f_0005', Predicate.VISIBILITY, identity,
          VisibilityValue('V', 'raster_visible', 'visible', None)),
    ]


def render(registry):
    plan = plan_facts(registry)
    validate(plan)
    realization = Realizer(plan).realize()
    text = '\n'.join(fragment.text for fragment in realization.fragments)
    return text, realization, plan


class ExtractionInvariantTests(unittest.TestCase):
    """The contract is built from analysis, not from the rendered V4 prose."""

    def build(self, openings=()):
        try:
            from scene_fixtures import (box, camera_doc, character, keyframe, scene, shot,
                                        storyboard)
        except ImportError:
            from tests.scene_fixtures import (box, camera_doc, character, keyframe, scene, shot,
                                               storyboard)
        from spatial_director.camera import read_camera
        from spatial_director.projection import analyze_scene
        from spatial_director.render_context import RenderContext
        from spatial_director.semantic_v2.contract import contract_from_registry
        from spatial_director.semantic_v2.extract import build_registry
        document = scene(
            objects=[box('table', 'Work table', (0, .45, 3), (3.0, .9, .8))],
            characters=[character('niza', 'Niza', (-1.1, 0, 3.8), orientation_deg=0,
                                  picture='Picture 1'),
                        character('irma', 'Irma', (0.9, 0, 3.8), orientation_deg=0,
                                  picture='Picture 2')],
            walls=[box('wall_n', 'North wall', (0, 1.5, 6), (8, 3, .2)),
                   box('wall_s', 'South wall', (0, 1.5, -1), (8, 3, .2))],
            openings=list(openings))
        camera = camera_doc([shot('s1', 0, 2,
                                  [keyframe(0, (0, 1.6, 0), (0, 1.2, 3.8), 40),
                                   keyframe(2, (.4, 1.6, .2), (.4, 1.2, 3.8), 36)])], 2)
        parsed, _ = read_camera(storyboard(camera, 'A laboratory.'))
        analysis = analyze_scene(document, parsed, 2)
        context = RenderContext(analysis)
        registry = build_registry(analysis, None, None,
                                  prompt='[SCENE LOCK]\nA laboratory.\n\n'
                                         '<Picture 1>: Niza.\n<Picture 2>: Irma.',
                                  context=context)
        return analysis, registry, contract_from_registry(registry)

    def test_all_supported_families_are_typed_and_sourced(self):
        _analysis, registry, contract = self.build()
        predicates = {fact.predicate for fact in registry.facts}
        for predicate in (Predicate.IDENTITY, Predicate.REFERENCE, Predicate.POSITION,
                          Predicate.ORIENTATION, Predicate.RELATIVE_POSITION,
                          Predicate.DISTANCE, Predicate.ALIGNMENT, Predicate.SCREEN_BOUNDS,
                          Predicate.SCREEN_ORDER, Predicate.SCREEN_AREA, Predicate.DEPTH,
                          Predicate.VISIBILITY, Predicate.OCCLUSION,
                          Predicate.CAMERA, Predicate.CAMERA_VIEW,
                          Predicate.CAMERA_MOVE):
            self.assertIn(predicate, predicates)
        from spatial_director.semantic_v2.contract import digest
        self.assertEqual(contract['schema'], 'spatialdirector.semantic_facts/2.0')
        self.assertEqual(contract['sha256'], digest(registry))
        for fact in registry.facts:
            self.assertIsInstance(fact.coordinate_frame, CoordinateFrame)
            self.assertIsInstance(fact.temporal_scope, TemporalScope)
            self.assertIsInstance(fact.source, Source)
            self.assertIsInstance(fact.certainty, Certainty)
            fact.typed_value()

    def test_screen_order_only_uses_disjoint_intervals(self):
        _analysis, registry, _contract = self.build()
        bounds = {(fact.subject_id, fact.shot_id): fact.typed_value()
                  for fact in registry.facts if fact.predicate == Predicate.SCREEN_BOUNDS}
        for fact in registry.facts:
            if fact.predicate != Predicate.SCREEN_ORDER:
                continue
            value = fact.typed_value()
            first = bounds.get((fact.subject_id, fact.shot_id))
            second = bounds.get((fact.object_id, fact.shot_id))
            self.assertIsNotNone(first)
            self.assertIsNotNone(second)
            if value.separated_axis == 'horizontal':
                disjoint = first.x_max < second.x_min or second.x_max < first.x_min
            else:
                disjoint = first.y_max < second.y_min or second.y_max < first.y_min
            self.assertTrue(disjoint, fact.fact_id)

    def test_initial_frame_facts_do_not_claim_the_whole_shot(self):
        _analysis, registry, _contract = self.build()
        for predicate in (Predicate.SCREEN_BOUNDS, Predicate.SCREEN_AREA, Predicate.DEPTH,
                          Predicate.VISIBILITY, Predicate.CAMERA, Predicate.CAMERA_VIEW,
                          Predicate.SCREEN_ORDER, Predicate.SCREEN_OVERLAP,
                          Predicate.SCREEN_AXIS):
            for fact in registry.facts:
                if fact.predicate != predicate:
                    continue
                self.assertEqual(fact.temporal_scope, TemporalScope.FRAME, fact.fact_id)
                self.assertEqual(fact.start_s, fact.end_s, fact.fact_id)

    def test_projected_and_visible_bounds_stay_separate_for_a_large_opening(self):
        try:
            from scene_fixtures import box
        except ImportError:
            from tests.scene_fixtures import box
        _analysis, registry, _contract = self.build(
            openings=[box('door', 'Passage', (0, 1.5, 1.0), (8, 4, .1))])
        projected = [fact for fact in registry.facts
                     if fact.predicate == Predicate.PROJECTED_BOUNDS]
        self.assertTrue(projected)
        self.assertTrue(any(not fact.typed_value().fully_inside for fact in projected))
        for fact in projected:
            value = fact.typed_value()
            self.assertLessEqual(value.x_min, value.x_max)
            self.assertLessEqual(value.y_min, value.y_max)
            if value.intersects_frame:
                for number in (value.clipped_x_min, value.clipped_x_max,
                               value.clipped_y_min, value.clipped_y_max):
                    self.assertGreaterEqual(number, Decimal('0'))
                    self.assertLessEqual(number, Decimal('1'))
            else:
                self.assertIsNone(value.clipped_x_min)
                self.assertIsNone(value.clipped_x_max)
        for fact in registry.facts:
            if fact.predicate != Predicate.SCREEN_BOUNDS:
                continue
            value = fact.typed_value()
            self.assertIn(value.bounds_type, ('visible', 'approximate-visible'))
            for number in (value.x_min, value.x_max, value.y_min, value.y_max):
                self.assertGreaterEqual(number, Decimal('0'))
                self.assertLessEqual(number, Decimal('1'))
            centre_x = (value.x_min + value.x_max) / 2
            centre_y = (value.y_min + value.y_max) / 2
            expected_h = ('left' if centre_x < Decimal('1') / 3 else
                          'right' if centre_x > Decimal('2') / 3 else 'centre')
            expected_v = ('top' if centre_y < Decimal('1') / 3 else
                          'bottom' if centre_y > Decimal('2') / 3 else 'centre')
            self.assertEqual(value.region_horizontal, expected_h)
            self.assertEqual(value.region_vertical, expected_v)

    def test_registry_construction_is_deterministic(self):
        _analysis, first, one = self.build()
        _analysis, second, two = self.build()
        from spatial_director.semantic_v2.facts import registry_to_json
        self.assertEqual(registry_to_json(first), registry_to_json(second))
        self.assertEqual(one['sha256'], two['sha256'])


class FactContractTests(unittest.TestCase):
    def test_typed_fact_json_round_trip(self):
        registry = R([E('table', 'Work table')], basic_facts())
        from spatial_director.semantic_v2.facts import registry_from_json, registry_to_json
        again = registry_from_json(json.loads(json.dumps(registry_to_json(registry))))
        self.assertEqual(again.facts[2].typed_value(), registry.facts[2].typed_value())
        self.assertIsInstance(again.facts[2].typed_value().x_min, Decimal)

    def test_legacy_projected_screen_bounds_upgrade_without_losing_coordinates(self):
        from spatial_director.semantic_v2.facts import registry_from_json, registry_to_json
        for bounds_type in ('projected',):
            legacy = F('f_0720', Predicate.SCREEN_BOUNDS, 'niza',
                       ScreenBoundsValue(d(-6.302), d(0.061), d(-2.846), d(5.607), bounds_type,
                                         None, 'left', 'bottom'))
            registry = R([E('niza', 'Niza', kind='character', picture=1)], [legacy])
            upgraded = registry_from_json(json.loads(json.dumps(registry_to_json(registry))))
            fact = {item.fact_id: item for item in upgraded.facts}['f_0720']
            self.assertEqual(fact.predicate, Predicate.PROJECTED_BOUNDS)
            value = fact.typed_value()
            self.assertEqual(value.x_min, Decimal('-6.302'))
            self.assertEqual(value.x_max, Decimal('0.061'))
            self.assertEqual(value.clipped_x_min, Decimal('0'))
            self.assertEqual(value.clipped_x_max, Decimal('0.061'))
            self.assertTrue(any('upgraded to projected_bounds' in item
                                for item in upgraded.diagnostics))

        for bounds_type in ('visible', 'isolated', 'approximate-projected'):
            invalid = F('f_0721', Predicate.SCREEN_BOUNDS, 'niza',
                        ScreenBoundsValue(d(-6.302), d(0.061), d(-2.846), d(5.607),
                                          bounds_type, None, 'left', 'bottom'))
            registry = R([E('niza', 'Niza', kind='character', picture=1)], [invalid])
            unchanged = registry_from_json(json.loads(json.dumps(registry_to_json(registry))))
            self.assertEqual(unchanged.facts[0].predicate, Predicate.SCREEN_BOUNDS)
            self.assertTrue(validate(plan_facts(unchanged)).errors)

    def test_reserved_attachment_family_has_a_typed_value(self):
        from spatial_director.semantic_v2.facts import (AttachmentValue, fact_from_json,
                                                        fact_to_json)
        source = F('f_0200', Predicate.ATTACHMENT, 'a',
                   AttachmentValue('b', 'declared_parent', 'authored_relation'),
                   object_id='b', frame=CoordinateFrame.WORLD,
                   scope=TemporalScope.WHOLE_TAKE, source=Source.AUTHORED,
                   certainty=Certainty.REPORTED)
        again = fact_from_json(fact_to_json(source))
        self.assertEqual(again.typed_value(), source.typed_value())

    def test_unknown_predicate_is_rejected(self):
        from spatial_director.semantic_v2.facts import fact_from_json
        with self.assertRaises(ValueError):
            fact_from_json({'fact_id': 'x', 'predicate': 'invented', 'subject_id': 'a',
                            'coordinate_frame': 'screen', 'temporal_scope': 'shot',
                            'source': 'rendered_composition', 'certainty': 'resolved',
                            'value': {}})


class PlannerValidatorTests(unittest.TestCase):
    def test_signed_camera_centre_depth_and_nonfinite_values(self):
        facts = []
        for value in (Decimal('-0.19247'), Decimal('0'), Decimal('1.5')):
            depth = F('f_0006', Predicate.DEPTH, 'table',
                      DepthValue(value, d(.1), d(.3), 'foreground'), frame=CoordinateFrame.CAMERA)
            self.assertFalse(validate(plan_facts(R([E('table', 'Work table')], facts + [depth]))).errors)
        proxy = F('f_0006', Predicate.DEPTH, 'table',
                  DepthValue(Decimal('-0.19247'), None, None, 'foreground'),
                  frame=CoordinateFrame.CAMERA, certainty=Certainty.PROXY_CONFIRMED)
        self.assertFalse(validate(plan_facts(R([E('table', 'Work table')], [proxy]))).errors)
        for value in (Decimal('NaN'), Decimal('Infinity'), Decimal('-Infinity')):
            depth = F('f_0006', Predicate.DEPTH, 'table',
                      DepthValue(value, d(.1), d(.3), 'foreground'), frame=CoordinateFrame.CAMERA)
            report = validate(plan_facts(R([E('table', 'Work table')], facts + [depth])))
            self.assertTrue(any('not finite' in error for error in report.errors))

    def test_duplicate_fact_is_excluded_not_repeated(self):
        facts = basic_facts()
        # Use the public dataclass constructor so the duplicate keeps every typed field.
        duplicate = Fact('f_0099', facts[2].predicate, facts[2].subject_id, facts[2].object_id,
                         facts[2].value, facts[2].coordinate_frame, facts[2].temporal_scope,
                         facts[2].source, facts[2].certainty, facts[2].unit, facts[2].shot_id,
                         facts[2].start_s, facts[2].end_s, facts[2].measurement,
                         facts[2].uncertainty, facts[2].evidence)
        plan = plan_facts(R([E('table', 'Work table')], facts + [duplicate]))
        self.assertEqual(len(plan.redundant), 1)
        self.assertIn(duplicate.fact_id, [item for item, _ in plan.exclusions])

    def test_screen_bounds_on_offscreen_entity_is_rejected(self):
        facts = basic_facts()
        visibility = Fact('f_0100', Predicate.VISIBILITY, 'table', None,
                          VisibilityValue('O', 'outside_frame', 'outside', None),
                          CoordinateFrame.SCREEN, TemporalScope.SHOT, Source.RENDERED,
                          Certainty.PROJECTED, None, 's1', d(0), d(0), '', None, ())
        report = validate(plan_facts(R([E('table', 'Work table')], facts + [visibility])))
        self.assertFalse(report.ok)
        self.assertTrue(any('non-visible entity' in error for error in report.errors))

    def test_indeterminate_overlap_cannot_be_certain(self):
        facts = basic_facts() + [
            F('f_0101', Predicate.SCREEN_OVERLAP, 'table',
              ScreenOverlapValue('indeterminate', 'other', None, 'touching', 'overlap'),
              object_id='other', certainty=Certainty.RASTER_CONFIRMED)]
        report = validate(plan_facts(R([E('table', 'Work table'),
                                        E('other', 'Other', kind='character')], facts)))
        self.assertTrue(any('indeterminate' in error for error in report.errors))


class ProjectedBoundsTests(unittest.TestCase):
    def projected(self, fid, subject, x0, x1, y0, y1):
        intersection = frame_intersection(d(x0), d(x1), d(y0), d(y1))
        return F(fid, Predicate.PROJECTED_BOUNDS, subject,
                 ProjectedBoundsValue(
                     d(x0), d(x1), d(y0), d(y1),
                     intersection.clipped_x_min, intersection.clipped_x_max,
                     intersection.clipped_y_min, intersection.clipped_y_max,
                     intersection.intersects, intersection.fully_inside,
                     intersection.fully_outside, intersection.edges,
                     'mathematical_projection'),
                 source=Source.RENDERED, certainty=Certainty.PROJECTED)

    def test_f_0720_projection_keeps_source_and_derives_clipping(self):
        intersection = frame_intersection(d(-6.302), d(0.061), d(-2.846), d(5.607))
        self.assertTrue(intersection.intersects)
        self.assertFalse(intersection.fully_inside)
        self.assertFalse(intersection.fully_outside)
        self.assertEqual(intersection.clipped_x_min, Decimal('0'))
        self.assertEqual(intersection.clipped_x_max, Decimal('0.061'))
        self.assertEqual(intersection.clipped_y_min, Decimal('0'))
        self.assertEqual(intersection.clipped_y_max, Decimal('1'))
        self.assertEqual(intersection.edges, ('left', 'top', 'bottom'))

    def test_visible_bounds_cannot_reuse_projected_coordinates(self):
        bad = F('f_0720', Predicate.SCREEN_BOUNDS, 'niza',
                ScreenBoundsValue(d(-6.302), d(0.061), d(-2.846), d(5.607), 'projected',
                                  None, 'left', 'bottom'))
        report = validate(plan_facts(R([E('niza', 'Niza', kind='character', picture=1)], [bad])))
        self.assertFalse(report.ok)
        self.assertTrue(any('visible-bound types' in error for error in report.errors))
        self.assertTrue(any('outside the visible screen range' in error for error in report.errors))

    def test_projected_bounds_fact_is_valid_typed_and_not_clipped(self):
        fact = self.projected('f_0720', 'niza', -6.302, 0.061, -2.846, 5.607)
        registry = R([E('niza', 'Niza', kind='character', picture=1)], [fact])
        report = validate(plan_facts(registry))
        self.assertTrue(report.ok, report.errors)
        value = fact.typed_value()
        self.assertEqual(value.x_min, Decimal('-6.302'))
        self.assertEqual(value.x_max, Decimal('0.061'))
        self.assertEqual(value.clipped_x_min, Decimal('0'))
        self.assertEqual(value.clipped_y_min, Decimal('0'))
        self.assertEqual(value.clipped_y_max, Decimal('1'))

    def test_projected_intersection_must_match_source_coordinates(self):
        from dataclasses import replace
        fact = self.projected('f_0720', 'niza', -6.302, 0.061, -2.846, 5.607)
        bad = replace(fact, value=replace(fact.typed_value(), clipped_x_max=d(.9)))
        report = validate(plan_facts(R([E('niza', 'Niza', kind='character', picture=1)],
                                      [bad])))
        self.assertTrue(any('intersection is inconsistent' in error for error in report.errors))

    def test_fully_outside_projection_is_not_described_as_visible(self):
        facts = [
            F('f_0001', Predicate.IDENTITY, 'crate',
              IdentityValue('Crate', 'Crate', 'object', None, True),
              frame=CoordinateFrame.CATEGORICAL, scope=TemporalScope.WHOLE_TAKE,
              source=Source.REFERENCE, certainty=Certainty.REPORTED),
            self.projected('f_0002', 'crate', -3.0, -2.0, -2.0, -1.0),
            F('f_0003', Predicate.VISIBILITY, 'crate',
              VisibilityValue('O', 'outside_frame', 'outside', None)),
        ]
        text, _, plan = render(R([E('crate', 'Crate', kind='character', picture=1)], facts))
        self.assertEqual(plan.role('f_0002').value, 'technical')
        self.assertNotIn('mathematical projection', text)
        self.assertNotIn('occupies', text)
        self.assertNotIn('visible area', text)
        self.assertIn('Crate stays outside the frame', text)

    def test_partial_projection_reports_full_and_clipped_bounds_separately(self):
        facts = [
            F('f_0001', Predicate.IDENTITY, 'crate',
              IdentityValue('Crate', 'Crate', 'object', None, True),
              frame=CoordinateFrame.CATEGORICAL, scope=TemporalScope.WHOLE_TAKE,
              source=Source.REFERENCE, certainty=Certainty.REPORTED),
            self.projected('f_0002', 'crate', -6.302, 0.061, -2.846, 5.607),
            F('f_0003', Predicate.VISIBILITY, 'crate',
              VisibilityValue('U', 'projected', 'outside', None)),
        ]
        text, _, plan = render(R([E('crate', 'Crate', kind='character', picture=1)], facts))
        projection = next(fact for fact in plan.registry.facts if fact.fact_id == 'f_0002')
        self.assertNotIn('-630.2%', text)
        self.assertNotIn('clipped intersection', text)
        self.assertIn('Crate is not confirmed in frame', text)
        # The source projection and the clipped intersection stay in the contract.
        self.assertEqual(projection.typed_value().x_min, Decimal('-6.302'))
        self.assertEqual(projection.typed_value().clipped_x_max, Decimal('0.061'))
        self.assertEqual(plan.role('f_0002').value, 'technical')

    def test_visible_entity_with_only_projected_bounds_keeps_the_projection(self):
        facts = [
            F('f_0001', Predicate.IDENTITY, 'niza',
              IdentityValue('Niza', 'Niza', 'character', 1, True),
              frame=CoordinateFrame.CATEGORICAL, scope=TemporalScope.WHOLE_TAKE,
              source=Source.REFERENCE, certainty=Certainty.REPORTED),
            self.projected('f_0002', 'niza', -0.5, 1.5, -0.5, 1.5),
            F('f_0003', Predicate.VISIBILITY, 'niza',
              VisibilityValue('V', 'raster_visible', 'visible', None)),
        ]
        text, _, _ = render(R([E('niza', 'Niza', kind='character', picture=1)], facts))
        self.assertNotIn('mathematical projection', text)
        self.assertNotIn('occupies', text)
        self.assertIn('Niza is confirmed visible; visible screen bounds are unavailable', text)

    def test_oversized_projection_keeps_out_of_frame_extents(self):
        facts = [
            F('f_0001', Predicate.IDENTITY, 'screen',
              IdentityValue('Screen', 'Screen', 'object', None, True),
              frame=CoordinateFrame.CATEGORICAL, scope=TemporalScope.WHOLE_TAKE,
              source=Source.REFERENCE, certainty=Certainty.REPORTED),
            self.projected('f_0002', 'screen', -0.5, 1.5, -0.5, 1.5),
            F('f_0003', Predicate.VISIBILITY, 'screen',
              VisibilityValue('U', 'projected', 'outside', None)),
        ]
        text, _, _ = render(R([E('screen', 'Screen', kind='character', picture=1)], facts))
        self.assertNotIn('X -50%–150%', text)
        self.assertNotIn('X 0%–100%', text)
        self.assertIn('Screen is not confirmed in frame', text)


class RegressionTests(unittest.TestCase):
    def test_tiny_visible_area_is_not_described_as_filling(self):
        registry = R([E('table', 'Work table')], basic_facts(area=0.05))
        text, _, _ = render(registry)
        self.assertIn('sliver of the work table', text)
        self.assertNotIn('fills', text.lower())
        self.assertNotIn('lower part of the frame', text.lower())

    def test_centred_character_keeps_physical_offset(self):
        person = E('niza', 'Niza', kind='character', picture=1, x=-1.1, z=3.8, w=.5, depth=.4,
                   h=1.68)
        table = E('table', 'Work table', x=0, z=3, w=3, depth=.8, h=.9)
        facts = [
            F('f_0001', Predicate.IDENTITY, 'niza',
              IdentityValue('Niza', 'Niza', 'character', 1, True),
              frame=CoordinateFrame.CATEGORICAL, scope=TemporalScope.WHOLE_TAKE,
              source=Source.REFERENCE, certainty=Certainty.REPORTED),
            F('f_0002', Predicate.SCREEN_BOUNDS, 'niza',
              ScreenBoundsValue(d(.45), d(.55), d(.2), d(.9), 'visible', d(20), 'centre', 'centre')),
            F('f_0003', Predicate.SCREEN_AREA, 'niza', ScreenAreaValue(d(20), d(100), 'raster_pixels')),
            F('f_0004', Predicate.RELATIVE_POSITION, 'niza',
              RelativePositionValue('station', 'table', 'north', '+z', d(.05), d(.2), 'west',
                                    None, 'base point to long edge', negative_end='west',
                                    positive_end='east'), object_id='table',
              frame=CoordinateFrame.ENTITY_LOCAL, scope=TemporalScope.WHOLE_TAKE,
              source=Source.GEOMETRY, certainty=Certainty.RESOLVED),
            F('f_0005', Predicate.DISTANCE, 'niza',
              DistanceValue(d(.27), 'base_point_to_footprint', 'long_edge', None), object_id='table',
              frame=CoordinateFrame.ENTITY_LOCAL, scope=TemporalScope.WHOLE_TAKE,
              source=Source.GEOMETRY, certainty=Certainty.RESOLVED, unit='m'),
        ]
        text, _, _ = render(R([person, table], facts))
        self.assertIn('stands along the northern long edge', text)
        self.assertIn('0.2 m from its western end', text)
        self.assertIn('0.27 m back from the edge', text)
        self.assertIn('45%–55% of the frame width', text)
        self.assertNotIn('centered', text.lower())

    def test_horizontal_axis_with_depth_change_stays_horizontal(self):
        registry = R([E('table', 'Work table')], basic_facts() + [
            F('f_0100', Predicate.SCREEN_AXIS, 'table',
              ScreenAxisValue('inside', d(.1), d(.5), d(.9), d(.52), 'horizontal',
                              'screen_right', 'recedes', False),
              certainty=Certainty.PROJECTED)])
        text, _, _ = render(registry)
        self.assertIn('runs horizontally toward screen-right', text)
        self.assertIn('recedes from the camera', text)
        self.assertNotIn('runs vertically', text.lower())
    def test_vertical_axis_near_edge_keeps_projection_and_crop(self):
        registry = R([E('table', 'Work table')], basic_facts() + [
            F('f_0100', Predicate.SCREEN_AXIS, 'table',
              ScreenAxisValue('leaves', d(.95), d(.1), d(.96), d(.9), 'vertical', None,
                              'approaches', False),
              certainty=Certainty.PROJECTED)])
        text, _, _ = render(registry)
        self.assertIn('runs vertically', text)
        self.assertIn('clipped by the frame boundary', text)

    def test_camera_along_object_is_not_across(self):
        registry = R([E('table', 'Work table')], basic_facts() + [
            F('f_0100', Predicate.CAMERA, 'camera',
              CameraRelationValue('s1', d(0), d(1.6), d(-2), d(0), d(1.2), d(3), 'north', d(40),
                                  'metric', 'table', 'south', 'west', d(2), None, None, None,
                                  None, None, None, None, 'along', d(0), None),
              frame=CoordinateFrame.CAMERA, source=Source.GEOMETRY,
              certainty=Certainty.RESOLVED)])
        text, _, _ = render(registry)
        self.assertIn('runs along the work table long axis', text)
        self.assertNotIn('across', text.lower())

    def test_visibility_event_keeps_exact_time_and_cause(self):
        registry = R([E('niza', 'Niza', kind='character', picture=1)], [
            F('f_0001', Predicate.IDENTITY, 'niza',
              IdentityValue('Niza', 'Niza', 'character', 1, True),
              frame=CoordinateFrame.CATEGORICAL, scope=TemporalScope.WHOLE_TAKE,
              source=Source.REFERENCE, certainty=Certainty.REPORTED),
            F('f_0002', Predicate.VISIBILITY_CHANGE, 'niza',
              EventValue('visibility_change', d('2.042'), None, 'VISIBLE', 'OUTSIDE', 'camera',
                         None, None, 'right'), frame=CoordinateFrame.SCREEN,
              scope=TemporalScope.INSTANT, source=Source.RENDERED,
              certainty=Certainty.RASTER_CONFIRMED, start='2.042', end='2.042')])
        text, _, _ = render(registry)
        self.assertIn('At 00:02.042, Niza leaves the frame at the right edge of the frame as the camera moves', text)
        self.assertIn('right edge of the frame', text)
        self.assertNotIn('Niza moves toward', text)

    def test_offscreen_and_unknown_are_never_visible(self):
        for category, expected in (('O', 'outside the frame'),
                                   ('U', 'not confirmed in frame')):
            facts = [F('f_0001', Predicate.IDENTITY, 'niza',
                       IdentityValue('Niza', 'Niza', 'character', 1, True),
                       frame=CoordinateFrame.CATEGORICAL, scope=TemporalScope.WHOLE_TAKE,
                       source=Source.REFERENCE, certainty=Certainty.REPORTED),
                     F('f_0002', Predicate.VISIBILITY, 'niza',
                       VisibilityValue(category, 'projected', 'outside', None))]
            text, _, _ = render(R([E('niza', 'Niza', kind='character', picture=1)], facts))
            self.assertIn(expected, text)
            self.assertNotIn('Niza is visible', text)

    def test_overlapping_intervals_do_not_create_an_order(self):
        facts = [
            F('f_0001', Predicate.IDENTITY, 'a', IdentityValue('A', 'A', 'character', 1, True),
              frame=CoordinateFrame.CATEGORICAL, scope=TemporalScope.WHOLE_TAKE,
              source=Source.REFERENCE, certainty=Certainty.REPORTED),
            F('f_0002', Predicate.IDENTITY, 'b', IdentityValue('B', 'B', 'character', 2, True),
              frame=CoordinateFrame.CATEGORICAL, scope=TemporalScope.WHOLE_TAKE,
              source=Source.REFERENCE, certainty=Certainty.REPORTED),
            F('f_0003', Predicate.SCREEN_OVERLAP, 'a',
              ScreenOverlapValue('partial', 'b', d(.3), 'overlap', 'overlap'), object_id='b',
              certainty=Certainty.SAMPLED),
        ]
        text, _, _ = render(R([E('a', 'A', kind='character', picture=1),
                               E('b', 'B', kind='character', picture=2)], facts))
        self.assertIn('partially overlap', text)
        self.assertIn('no left-to-right order', text)
        self.assertNotIn('to the left of', text)
        self.assertNotIn('to the right of', text)

    def test_claim_guard_rejects_unverified_fill(self):
        from spatial_director.semantic_v2.manifest import Fragment
        bad = Fragment('x', 'detailed_description', 'The Work table fills the frame.', ('f_0003',),
                       'cast_member_v1', True, {})
        with self.assertRaises(ClaimError):
            audit_claims((bad,), R([E('table', 'Work table')], basic_facts()))

    def test_protected_fragment_tampering_is_rejected(self):
        registry = R([E('table', 'Work table')], basic_facts())
        plan = plan_facts(registry)
        realization = Realizer(plan).realize()
        manifest = build_manifest(realization.fragments, plan)
        verify_manifest(manifest, registry)
        from spatial_director.semantic_v2.manifest import Manifest
        tampered = Manifest(tuple(
            type(fragment)(fragment.fragment_id, fragment.section,
                           fragment.text + ' changed', fragment.fact_ids, fragment.template_id,
                           fragment.protected, fragment.parameters, fragment.checksum)
            if fragment.protected else fragment for fragment in manifest.fragments),
            manifest.fact_ids, manifest.coverage, manifest.exclusions, manifest.sha256)
        with self.assertRaises(Exception):
            verify_manifest(tampered, registry)


class EditorTests(unittest.TestCase):
    def test_spatial_editor_text_is_rejected(self):
        from spatial_director.semantic_v2.editor import validate_additions
        registry = R([E('niza', 'Niza', kind='character', picture=1)], [],
                     author='<Picture 1>: Niza.')
        valid, diagnostics = validate_additions([{
            'shot_id': 's1', 'character_id': 'niza', 'kind': 'gesture', 'start_s': 0,
            'end_s': 1, 'text': 'moves to the left of the table'}], registry)
        self.assertEqual(valid, ())
        self.assertTrue(diagnostics)

    def test_valid_emotion_addition_is_rendered(self):
        from spatial_director.semantic_v2.editor import render_additions, validate_additions
        registry = R([E('niza', 'Niza', kind='character', picture=1)], [],
                     author='<Picture 1>: Niza.')
        valid, diagnostics = validate_additions([{
            'shot_id': 's1', 'character_id': 'niza', 'kind': 'expression', 'start_s': 0,
            'end_s': 4, 'text': 'quiet and resolute'}], registry)
        self.assertEqual(diagnostics, ())
        lines, _ = render_additions(valid, registry)
        self.assertEqual(lines['s1'], ['Throughout the shot, Niza\'s expression is quiet and resolute.'])


class MetamorphicTests(unittest.TestCase):
    def _station_registry(self, labels=('Niza', 'Work table'), shuffled=False):
        person = E('niza', labels[0], kind='character', picture=1, x=-1.1, z=3.8, w=.5,
                   depth=.4, h=1.68)
        table = E('table', labels[1], x=0, z=3, w=3, depth=.8, h=.9)
        facts = [
            F('f_0001', Predicate.IDENTITY, 'niza',
              IdentityValue(labels[0], labels[0], 'character', 1, True),
              frame=CoordinateFrame.CATEGORICAL, scope=TemporalScope.WHOLE_TAKE,
              source=Source.REFERENCE, certainty=Certainty.REPORTED),
            F('f_0002', Predicate.RELATIVE_POSITION, 'niza',
              RelativePositionValue('station', 'table', 'north', '+z', d(.05), d(.2), 'west',
                                    None, 'base point to long edge', negative_end='west',
                                    positive_end='east'), object_id='table',
              frame=CoordinateFrame.ENTITY_LOCAL, scope=TemporalScope.WHOLE_TAKE,
              source=Source.GEOMETRY, certainty=Certainty.RESOLVED),
        ]
        entities = [person, table]
        if shuffled:
            entities = [table, person]
            facts = list(reversed(facts))
        return R(entities, facts)

    def test_rename_changes_only_names(self):
        first, _, _ = render(self._station_registry(('Niza', 'Work table')))
        second, _, _ = render(self._station_registry(('Mira', 'Bench')))
        replaced = (first.replace('Niza', 'Mira').replace('work table', 'bench')
                    .replace('Work table', 'Bench'))
        self.assertEqual(replaced, second)

    def test_entity_order_does_not_change_structure(self):
        first, _, _ = render(self._station_registry(shuffled=False))
        second, _, _ = render(self._station_registry(shuffled=True))
        self.assertEqual(first, second)

    def test_mirrored_screen_composition_mirrors_order(self):
        def registry(bounds_a, bounds_b, order):
            facts = [
                F('f_0001', Predicate.IDENTITY, 'a', IdentityValue('A', 'A', 'character', 1, True),
                  frame=CoordinateFrame.CATEGORICAL, scope=TemporalScope.WHOLE_TAKE,
                  source=Source.REFERENCE, certainty=Certainty.REPORTED),
                F('f_0002', Predicate.IDENTITY, 'b', IdentityValue('B', 'B', 'character', 2, True),
                  frame=CoordinateFrame.CATEGORICAL, scope=TemporalScope.WHOLE_TAKE,
                  source=Source.REFERENCE, certainty=Certainty.REPORTED),
                F('f_0003', Predicate.SCREEN_BOUNDS, 'a',
                  ScreenBoundsValue(d(bounds_a[0]), d(bounds_a[1]), d(.2), d(.8), 'visible', d(10),
                                    'left' if bounds_a[0] < .5 else 'right', 'centre')),
                F('f_0004', Predicate.SCREEN_AREA, 'a', ScreenAreaValue(d(10), d(100), 'raster_pixels')),
                F('f_0005', Predicate.SCREEN_BOUNDS, 'b',
                  ScreenBoundsValue(d(bounds_b[0]), d(bounds_b[1]), d(.2), d(.8), 'visible', d(10),
                                    'left' if bounds_b[0] < .5 else 'right', 'centre')),
                F('f_0006', Predicate.SCREEN_AREA, 'b', ScreenAreaValue(d(10), d(100), 'raster_pixels')),
                F('f_0007', Predicate.SCREEN_ORDER, 'a', ScreenOrderValue(order, 'b', 'horizontal'),
                  object_id='b', certainty=Certainty.SAMPLED),
            ]
            return R([E('a', 'A', kind='character', picture=1),
                      E('b', 'B', kind='character', picture=2)], facts)
        left, _, _ = render(registry((.1, .3), (.6, .8), 'left_of'))
        right, _, _ = render(registry((.7, .9), (.2, .4), 'right_of'))
        self.assertIn('From screen-left to screen-right: A and B', left)
        self.assertIn('From screen-left to screen-right: B and A', right)

    def test_world_translation_preserves_relative_facts(self):
        def registry(dx, dz):
            person = E('niza', 'Niza', kind='character', picture=1, x=-1.1 + dx, z=3.8 + dz,
                       w=.5, depth=.4, h=1.68)
            table = E('table', 'Work table', x=dx, z=3 + dz, w=3, depth=.8, h=.9)
            facts = [
                F('f_0001', Predicate.IDENTITY, 'niza',
                  IdentityValue('Niza', 'Niza', 'character', 1, True),
                  frame=CoordinateFrame.CATEGORICAL, scope=TemporalScope.WHOLE_TAKE,
                  source=Source.REFERENCE, certainty=Certainty.REPORTED),
                F('f_0002', Predicate.POSITION, 'niza',
                  PositionValue(d(-1.1 + dx), d(0), d(3.8 + dz), d(.5), d(.4), d(1.68), d(0),
                                'box'), frame=CoordinateFrame.WORLD,
                  scope=TemporalScope.WHOLE_TAKE, source=Source.GEOMETRY,
                  certainty=Certainty.RESOLVED),
                F('f_0003', Predicate.POSITION, 'table',
                  PositionValue(d(dx), d(0), d(3 + dz), d(3), d(.8), d(.9), d(0), 'box'),
                  frame=CoordinateFrame.WORLD, scope=TemporalScope.WHOLE_TAKE,
                  source=Source.GEOMETRY, certainty=Certainty.RESOLVED),
                F('f_0004', Predicate.RELATIVE_POSITION, 'niza',
                  RelativePositionValue('station', 'table', 'north', '+z', d(.05), d(.2),
                                        'west', None, 'base point to long edge',
                                        negative_end='west', positive_end='east'),
                  object_id='table', frame=CoordinateFrame.ENTITY_LOCAL,
                  scope=TemporalScope.WHOLE_TAKE, source=Source.GEOMETRY,
                  certainty=Certainty.RESOLVED),
                F('f_0005', Predicate.ORIENTATION, 'niza',
                  OrientationValue('north', d(0), None, None, None, False),
                  frame=CoordinateFrame.WORLD, scope=TemporalScope.WHOLE_TAKE,
                  source=Source.GEOMETRY, certainty=Certainty.RESOLVED),
            ]
            return R([person, table], facts)
        first, _, _ = render(registry(0, 0))
        second, _, _ = render(registry(10, 7))
        first_station = [line for line in first.splitlines() if 'stands along' in line]
        second_station = [line for line in second.splitlines() if 'stands along' in line]
        self.assertEqual(first_station, second_station)
        self.assertIn('Niza faces north', first)
        self.assertIn('Niza faces north', second)

    def test_additional_visible_character_changes_the_cast(self):
        base = R([E('niza', 'Niza', kind='character', picture=1)], [
            F('f_0001', Predicate.IDENTITY, 'niza',
              IdentityValue('Niza', 'Niza', 'character', 1, True),
              frame=CoordinateFrame.CATEGORICAL, scope=TemporalScope.WHOLE_TAKE,
              source=Source.REFERENCE, certainty=Certainty.REPORTED),
            F('f_0002', Predicate.SCREEN_BOUNDS, 'niza',
              ScreenBoundsValue(d(.1), d(.3), d(.2), d(.9), 'visible', d(10), 'left', 'centre')),
            F('f_0003', Predicate.SCREEN_AREA, 'niza', ScreenAreaValue(d(10), d(100), 'raster_pixels')),
            F('f_0004', Predicate.VISIBILITY, 'niza',
              VisibilityValue('V', 'raster_visible', 'visible', None)),
        ])
        expanded = R([E('niza', 'Niza', kind='character', picture=1),
                      E('irma', 'Irma', kind='character', picture=2)], list(base.facts) + [
            F('f_0101', Predicate.IDENTITY, 'irma',
              IdentityValue('Irma', 'Irma', 'character', 2, True),
              frame=CoordinateFrame.CATEGORICAL, scope=TemporalScope.WHOLE_TAKE,
              source=Source.REFERENCE, certainty=Certainty.REPORTED),
            F('f_0102', Predicate.SCREEN_BOUNDS, 'irma',
              ScreenBoundsValue(d(.6), d(.8), d(.2), d(.9), 'visible', d(10), 'right', 'centre')),
            F('f_0103', Predicate.SCREEN_AREA, 'irma', ScreenAreaValue(d(10), d(100), 'raster_pixels')),
            F('f_0104', Predicate.VISIBILITY, 'irma',
              VisibilityValue('V', 'raster_visible', 'visible', None)),
        ])
        one, _, _ = render(base)
        two, _, _ = render(expanded)
        self.assertNotIn('Irma', one)
        self.assertIn('Irma', two)
        self.assertIn('occupies 60%–80% of the frame width', two)

    def test_irrelevant_offscreen_object_does_not_change_text(self):
        base = basic_facts()
        base_registry = R([E('table', 'Work table')], base)
        extra = E('crate', 'Crate', x=9, z=9)
        extra_facts = [
            F('f_0901', Predicate.IDENTITY, 'crate',
              IdentityValue('Crate', 'Crate', 'object', None, True),
              frame=CoordinateFrame.CATEGORICAL, scope=TemporalScope.WHOLE_TAKE,
              source=Source.REFERENCE, certainty=Certainty.REPORTED),
            F('f_0902', Predicate.POSITION, 'crate',
              PositionValue(d(9), d(0), d(9), d(1), d(1), d(1), d(0), 'box'),
              frame=CoordinateFrame.WORLD, scope=TemporalScope.WHOLE_TAKE,
              source=Source.GEOMETRY, certainty=Certainty.RESOLVED),
            F('f_0903', Predicate.ORIENTATION, 'crate',
              OrientationValue('world +X', d(0), None, None, None, False),
              frame=CoordinateFrame.WORLD, scope=TemporalScope.WHOLE_TAKE,
              source=Source.GEOMETRY, certainty=Certainty.RESOLVED),
            F('f_0904', Predicate.VISIBILITY, 'crate',
              VisibilityValue('O', 'outside_frame', 'outside', None)),
        ]
        expanded = R([E('table', 'Work table'), extra], base + extra_facts)
        first, _, _ = render(base_registry)
        second, _, _ = render(expanded)
        self.assertEqual(first, second)


class PropertyTests(unittest.TestCase):
    def test_area_and_orientation_invariants_over_generated_values(self):
        rng = random.Random(20261206)
        for _ in range(120):
            area = rng.choice([0.0, 0.05, 0.09, 0.1, 0.5, 5, 40, 99])
            x_min = rng.uniform(.7, .99)
            y_min = rng.uniform(.7, .99)
            facts = basic_facts(area=area)
            facts[2] = F('f_0003', Predicate.SCREEN_BOUNDS, 'table',
                         ScreenBoundsValue(d(x_min), d(1), d(y_min), d(1), 'visible', d(area),
                                           'right', 'bottom'))
            text, _, _ = render(R([E('table', 'Work table')], facts))
            tiny = 0 < area < 0.8
            self.assertEqual('sliver' in text, tiny)
            self.assertNotIn('fills', text.lower())

    def test_station_fraction_and_axis_orientation_are_deterministic(self):
        rng = random.Random(7)
        for _ in range(80):
            fraction = rng.uniform(0, 1)
            facts = [
                F('f_0001', Predicate.IDENTITY, 'niza',
                  IdentityValue('Niza', 'Niza', 'character', 1, True),
                  frame=CoordinateFrame.CATEGORICAL, scope=TemporalScope.WHOLE_TAKE,
                  source=Source.REFERENCE, certainty=Certainty.REPORTED),
                F('f_0002', Predicate.RELATIVE_POSITION, 'niza',
                  RelativePositionValue('station', 'table', 'north', '+z', d(fraction), d(.2),
                                        'west', None, 'base point to long edge',
                                        negative_end='west', positive_end='east'),
                  object_id='table', frame=CoordinateFrame.ENTITY_LOCAL,
                  scope=TemporalScope.WHOLE_TAKE, source=Source.GEOMETRY,
                  certainty=Certainty.RESOLVED),
            ]
            text, _, _ = render(R([E('niza', 'Niza', kind='character', picture=1),
                                   E('table', 'Work table')], facts))
            self.assertIn('0.2 m from its western end', text)
            self.assertIn('northern long edge', text)

    def test_axis_word_matches_orientation_for_generated_axes(self):
        rng = random.Random(99)
        for _ in range(80):
            orientation = rng.choice(['horizontal', 'vertical', 'diagonal'])
            depth = rng.choice(['recedes', 'approaches', 'level'])
            facts = basic_facts() + [
                F('f_0500', Predicate.SCREEN_AXIS, 'table',
                  ScreenAxisValue('inside', d(.1), d(.1), d(.9), d(.9), orientation,
                                  'screen_right', depth, False), certainty=Certainty.PROJECTED)]
            text, _, _ = render(R([E('table', 'Work table')], facts))
            expected = {'horizontal': 'horizontally', 'vertical': 'vertically',
                        'diagonal': 'diagonally'}[orientation]
            self.assertIn(expected, text)
            self.assertIn({'recedes': 'recedes from the camera',
                           'approaches': 'approaches the camera',
                           'level': 'nearly constant camera depth'}[depth], text)


if __name__ == '__main__':
    unittest.main()
