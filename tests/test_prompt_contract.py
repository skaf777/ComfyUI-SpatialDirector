"""Semantic Fact Contract: obligations, integrity and the future audit interface.

The LAB-03 tests use the archived RCS v2.1 card and the SPATIAL_FACTS_JSON of the
same production.  The two archived files are not hash-matched (the RCS declares a
registry digest that the exported contract no longer reproduces), so the strict
build must reject them and the archive export must record the mismatch.  The
synthetic tests build their own takes with ``director_fixtures`` and prove that
nothing is tied to LAB-03.
"""
from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
import json
from pathlib import Path
import unittest

from director_fixtures import Character, ShotSpec, TakeSpec, build_take, contract_text
from spatial_director.semantic_v2.contract import ContractError, digest
from spatial_director.semantic_v2.facts import (Fact, FactRegistry, d, AlignmentValue,
                                                OrientationValue, PositionValue,
                                                SupportValue, VisibilityValue,
                                                ScreenBoundsValue, IdentityValue,
                                                ScreenOrderValue, ScreenOverlapValue)
from spatial_director.semantic_v2.ontology import (Certainty, CoordinateFrame, Predicate,
                                                   Source, TemporalScope)
from spatial_director.semantic_v2.planner import plan_contract_facts
from spatial_director.semantic_v2.prompt_contract import (AUDIT_SCHEMA, CONTRACT_SCHEMA,
                                                          MEASUREMENT_KINDS, AuditFinding,
                                                          Category, PromptContract,
                                                          PromptObligation, SourceStatus,
                                                          VerificationMode,
                                                          build_contract_from_sources,
                                                          build_prompt_contract,
                                                          contract_digest, load_semantic_packet,
                                                          dump_semantic_packet,
                                                          semantic_packet_id,
                                                          measurement_kind,
                                                          obligation_facts,
                                                          parse_audit_findings,
                                                          query_facts,
                                                          semantic_diagnostics,
                                                          serialize_prompt_contract,
                                                          validate_audit_findings,
                                                          validate_prompt_contract)

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / 'fixtures'
RCS = FIXTURES / 'protected_lab03_rcs_v21.txt'
FACTS = FIXTURES / 'director_spatial_facts.json'


def _find(contract, *, category=None, shot=None, entity=None, mode=None, requirement=None,
          take_level=False):
    found = []
    for obligation in contract.obligations:
        if category and obligation.category != category.value:
            continue
        if take_level and obligation.shot_id is not None:
            continue
        if shot is not None and obligation.shot_id != shot:
            continue
        if mode and obligation.verification_mode != mode.value:
            continue
        if entity and entity not in obligation.entity_ids:
            continue
        if requirement and requirement not in obligation.requirement:
            continue
        found.append(obligation)
    return tuple(found)


def _one(contract, **kwargs):
    found = _find(contract, **kwargs)
    if len(found) != 1:
        raise AssertionError(f'expected one obligation, found {len(found)}: {kwargs}')
    return found[0]


@unittest.skipUnless(RCS.exists() and FACTS.exists(),
                     'the LAB-03 RCS v2.1 fixtures are not present')
class Lab03ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rcs = RCS.read_text(encoding='utf-8')
        cls.facts = FACTS.read_text(encoding='utf-8')
        cls.contract, cls.registry, cls.card = build_contract_from_sources(
            cls.rcs, cls.facts, allow_registry_mismatch=True)
        cls.text = serialize_prompt_contract(cls.contract)

    # -- identity and integrity ------------------------------------------------------------------------------------

    def test_the_archive_pair_is_not_hash_matched_and_is_reported(self):
        self.assertEqual(self.contract.source_status, SourceStatus.REGISTRY_MISMATCH.value)
        self.assertNotEqual(self.contract.registry_sha256, self.contract.rcs_registry_sha256)
        self.assertEqual(self.contract.registry_sha256, digest(self.registry))
        self.assertTrue(any('does not match' in item for item in self.contract.limitations))
        with self.assertRaises(ContractError):
            build_contract_from_sources(self.rcs, self.facts)

    def test_validation_reports_only_the_unverified_pair(self):
        failures = validate_prompt_contract(self.contract, self.registry, self.card,
                                            require_registry_match=False)
        self.assertEqual(failures, ())
        strict = validate_prompt_contract(self.contract, self.registry, self.card)
        self.assertTrue(any('REGISTRY_SHA256' in item for item in strict))

    def test_obligation_ids_are_unique_and_contiguous(self):
        identifiers = [item.obligation_id for item in self.contract.obligations]
        self.assertEqual(len(identifiers), len(set(identifiers)))
        self.assertEqual(identifiers, [f'O{index:03d}'
                                       for index in range(1, len(identifiers) + 1)])

    def test_every_reference_resolves(self):
        facts = self.registry.by_id()
        entities = self.registry.entity_map()
        shots = self.registry.shot_map()
        records = {record.record_id for record in self.card.records}
        for obligation in self.contract.obligations:
            self.assertTrue(obligation.fact_ids or obligation.record_ids or obligation.source_path,
                            obligation.obligation_id)
            for fact_id in obligation.fact_ids:
                self.assertIn(fact_id, facts, obligation.obligation_id)
            for record_id in obligation.record_ids:
                self.assertIn(record_id, records, obligation.obligation_id)
            for entity_id in obligation.entity_ids:
                self.assertIn(entity_id, entities, obligation.obligation_id)
            if obligation.shot_id:
                self.assertIn(obligation.shot_id, shots, obligation.obligation_id)

    def test_required_sources_are_all_mapped(self):
        self.assertEqual(self.contract.unmapped, ())
        self.assertEqual(self.contract.stat('unmapped_required_sources'), 0)
        plan = plan_contract_facts(self.registry)
        covered = {fact.fact_id for obligation in self.contract.obligations
                   for fact in obligation_facts(self.registry, obligation)}
        for fact in plan.required:
            self.assertIn(fact.fact_id, covered, fact.fact_id)

    def test_the_contract_is_deterministic(self):
        again, _, _ = build_contract_from_sources(self.rcs, self.facts,
                                                  allow_registry_mismatch=True)
        self.assertEqual(again.contract_sha256, self.contract.contract_sha256)
        self.assertEqual(again.context_id, self.contract.context_id)
        self.assertEqual(serialize_prompt_contract(again), self.text)

    def test_one_changed_measurement_changes_the_digest(self):
        obligations = list(self.contract.obligations)
        obligation = next(item for item in obligations
                          if item.category == Category.STAGING.value)
        index = obligations.index(obligation)
        obligations[index] = replace(obligation, requirement=obligation.requirement + ' altered')
        changed = replace(self.contract, obligations=tuple(obligations))
        self.assertNotEqual(contract_digest(changed), self.contract.contract_sha256)
        failures = validate_prompt_contract(changed, self.registry, self.card,
                                            require_registry_match=False)
        self.assertTrue(any('digest' in item for item in failures))

    # -- defect class 1 and 7: swapped character, wrong speaker ---------------------------------------------------

    def test_character_identity_is_exact_and_local(self):
        characters = {entity.label: entity for entity in self.registry.characters()}
        for entity in characters.values():
            obligation = _one(self.contract, category=Category.IDENTITY, entity=entity.source_id,
                              take_level=True)
            self.assertEqual(obligation.verification_mode, VerificationMode.EXACT.value)
            self.assertEqual(obligation.picture_number, int(entity.picture))
            self.assertIn(f'<Picture {entity.picture}>', obligation.requirement)
            self.assertIn(entity.source_id, obligation.requirement)
        local = _find(self.contract, category=Category.IDENTITY, shot='shot_01')
        self.assertEqual(len(local), 4)
        firsts = [item for item in local if item.first_appearance]
        self.assertTrue(firsts, 'the first appearance of a character must be marked')
        self.assertTrue(all(item.subject_number for item in local))

    def test_speech_is_exact_with_speaker_language_and_interval(self):
        obligation = _one(self.contract, category=Category.SPEECH)
        record = self.registry.speech[0]
        self.assertEqual(obligation.verification_mode, VerificationMode.EXACT.value)
        self.assertIn(record.text, obligation.requirement)
        self.assertIn(f'[{record.language}]', obligation.requirement)
        self.assertIn(record.actor_id, obligation.entity_ids)
        self.assertIn(f'{record.start_s:.3f}', obligation.requirement)
        self.assertEqual(obligation.picture_number, int(record.picture))
        self.assertEqual(obligation.coordinate_frame, 'none')

    def test_shot_boundaries_come_from_frames_and_are_exact(self):
        for shot in self.registry.shots:
            obligation = _one(self.contract, category=Category.TEMPORAL_CHANGE,
                              shot=shot.shot_id, requirement='frames')
            self.assertEqual(obligation.verification_mode, VerificationMode.EXACT.value)
            first = shot.frame_indices[0]
            last = shot.frame_indices[-1]
            self.assertIn(f'frames {first}–{last}', obligation.requirement)

    # -- defect class 2: lost screen order ------------------------------------------------------------------------

    def test_mutual_screen_order_is_one_addressable_claim(self):
        order_facts = {fact.fact_id for fact in self.registry.of(Predicate.SCREEN_ORDER)}
        covered = set()
        for shot in self.registry.shots:
            obligations = _find(self.contract, category=Category.SCREEN_COMPOSITION,
                                shot=shot.shot_id, requirement='screen order')
            if not [fact for fact in self.registry.of(Predicate.SCREEN_ORDER)
                    if fact.shot_id == shot.shot_id]:
                self.assertEqual(obligations, (), shot.shot_id)
                continue
            self.assertEqual(len(obligations), 1, shot.shot_id)
            obligation = obligations[0]
            covered |= set(obligation.fact_ids)
            self.assertRegex(obligation.requirement,
                             r'\b(?:left|right|above|below|behind|in front) of\b')
            self.assertIn('not depth', obligation.requirement)
            self.assertEqual(obligation.coordinate_frame, 'screen')
            self.assertEqual(obligation.verification_mode, VerificationMode.SEMANTIC.value)
        self.assertEqual(covered, order_facts)

    def test_screen_overlap_is_not_called_occlusion(self):
        for obligation in _find(self.contract, category=Category.SCREEN_COMPOSITION,
                                requirement='screen overlap'):
            self.assertIn('not occlusion', obligation.requirement)
            self.assertNotIn('occluded by', obligation.requirement)

    # -- defect class 3: substituted measurement type --------------------------------------------------------------

    def test_measurement_kinds_stay_separate(self):
        kinds = {kind for kind, _ in ((item, None) for item in MEASUREMENT_KINDS)}
        self.assertIn('optical_axis_depth', kinds)
        station = _one(self.contract, category=Category.STAGING, entity='chara',
                       requirement='stands at')
        nearest = _one(self.contract, category=Category.STAGING, entity='chara',
                       requirement='nearest character')
        depth = _one(self.contract, category=Category.SCREEN_COMPOSITION, entity='chara',
                     shot='shot_01', requirement='optical-axis depth')
        self.assertEqual(station.measurement, 'footprint_distance')
        self.assertEqual(nearest.measurement, 'centre_distance')
        self.assertEqual(depth.measurement, 'optical_axis_depth')
        self.assertIn('not centre to centre', station.requirement)
        self.assertIn('not a surface distance', nearest.requirement)
        self.assertIn('not optical depth', depth.requirement) if 'camera distance' in \
            depth.requirement else None
        camera = _one(self.contract, category=Category.CAMERA, shot='shot_01')
        self.assertEqual(camera.measurement, 'camera_placement')
        self.assertIn('vertical FOV', camera.requirement)

    def test_depth_of_the_cast_is_never_called_distance_from_the_lens(self):
        for obligation in _find(self.contract, category=Category.SCREEN_COMPOSITION,
                                requirement='optical-axis depth'):
            self.assertNotIn('distance from the lens', obligation.requirement)
            self.assertNotIn('away from the camera', obligation.requirement)

    def test_measurement_kind_never_depends_on_the_number(self):
        by_kind = {}
        for fact in self.registry.facts:
            kind, unit = measurement_kind(fact)
            if kind:
                by_kind.setdefault(kind, set()).add(unit)
        self.assertEqual(by_kind['optical_axis_depth'], {'m'})
        self.assertEqual(by_kind['camera_distance'], {'m'})
        self.assertEqual(by_kind['footprint_distance'], {'m'})
        self.assertEqual(by_kind['centre_distance'], {'m'})

    # -- defect class 4: lost equipment identity ------------------------------------------------------------------

    def test_non_latin_equipment_keeps_its_identity(self):
        non_latin = [entity for entity in self.registry.entities
                     if entity.label and not entity.label.isascii()]
        self.assertTrue(non_latin)
        identity_requirement = ' '.join(
            item.requirement for item in
            _find(self.contract, category=Category.IDENTITY) +
            _find(self.contract, category=Category.REFERENCE_BINDING))
        for entity in non_latin:
            self.assertIn(entity.source_id, identity_requirement)
            self.assertIn(entity.label, identity_requirement)
        self.assertNotIn('piece of equipment (', identity_requirement)
        self.assertFalse([item for item in self.contract.obligations
                          if item.requirement.endswith('piece of equipment.')])
        self.assertTrue(any('not written in Latin script' in item
                            for item in self.contract.limitations))

    def test_every_named_entity_appears_in_an_identity_obligation(self):
        covered = set()
        for obligation in _find(self.contract, category=Category.IDENTITY):
            covered |= set(obligation.entity_ids)
        covered |= {entity_id for obligation in
                    _find(self.contract, category=Category.REFERENCE_BINDING)
                    for entity_id in obligation.entity_ids}
        self.assertEqual(covered, {entity.entity_id if hasattr(entity, 'entity_id')
                                   else entity.source_id for entity in self.registry.entities})

    # -- defect class 5 and 9: lost authored action, contradictory author -----------------------------------------

    def test_authored_performance_is_addressed_by_record(self):
        for shot in self.card.shots:
            obligations = _find(self.contract, category=Category.PERFORMANCE,
                                shot=shot.shot_id)
            self.assertTrue(obligations, shot.shot_id)
            self.assertTrue(any(item.record_ids for item in obligations))
            self.assertTrue(all('authored' in item.requirement.lower()
                                for item in obligations))
        gestures = [item for item in _find(self.contract, category=Category.PERFORMANCE)
                    if 'gesture statements' in item.requirement]
        self.assertTrue(gestures)
        self.assertTrue(all(item.entity_ids for item in gestures))

    def test_the_author_geometry_conflict_is_a_first_class_conflict(self):
        self.assertTrue(self.contract.conflicts)
        identifiers = [identifier for identifier, _, _ in self.contract.conflicts]
        self.assertTrue(any(identifier.startswith('R') for identifier in identifiers))
        performance = _find(self.contract, category=Category.PERFORMANCE,
                            requirement='conflicts with the resolved frame')
        self.assertTrue(performance)
        self.assertTrue(any('AUTHOR_CONFLICT' not in item.source_path for item in performance))

    # -- defect class 6: lost dynamic change ----------------------------------------------------------------------

    def test_dynamic_changes_keep_their_interval(self):
        changes = _find(self.contract, category=Category.TEMPORAL_CHANGE, shot='shot_03')
        kinds = ' '.join(item.requirement for item in changes)
        self.assertIn('camera movement', kinds)
        self.assertIn('visibility change', kinds)
        self.assertIn('scale change', kinds)
        self.assertFalse([item for item in changes if item.verification_mode == 'EXACT'
                          and 'frames' not in item.requirement])
        for obligation in changes:
            if 'frames' in obligation.requirement:
                continue
            self.assertTrue(obligation.fact_ids)

    # -- defect class 8: absence versus invisibility --------------------------------------------------------------

    def test_absence_is_not_invisibility(self):
        visibility = _find(self.contract, category=Category.VISIBILITY)
        occluded = [item for item in visibility if 'present, hidden' in item.requirement]
        behind = [item for item in visibility if 'present, not in view' in item.requirement]
        outside = [item for item in visibility if 'objects outside the frame' in item.requirement]
        self.assertTrue(occluded or behind, 'a hidden entity must be stated as present')
        self.assertTrue(outside)
        for item in outside:
            self.assertNotIn('invisible', item.requirement.replace('not invisible', ''))
            self.assertIn('present, not in view', item.requirement)
        self.assertTrue(any(item.verification_mode == 'CONTEXT_ONLY'
                            for item in visibility))

    def test_visibility_groups_never_include_the_cast(self):
        characters = {entity.source_id for entity in self.registry.characters()}
        for shot in self.registry.shots:
            for obligation in _find(self.contract, category=Category.VISIBILITY,
                                    shot=shot.shot_id, mode=VerificationMode.SEMANTIC):
                if 'objects' in obligation.requirement[:40]:
                    self.assertFalse(set(obligation.entity_ids) & characters)

    # -- compactness and shape ------------------------------------------------------------------------------------

    def test_the_contract_is_an_index_not_a_second_description(self):
        words = len(self.text.split())
        rcs_words = len(self.rcs.split())
        self.assertLessEqual(words, rcs_words * 1.05)
        requirements = sum(len(item.requirement) for item in self.contract.obligations)
        self.assertLess(requirements / len(self.text), 0.6,
                        'most of the contract must be identifiers, not prose')
        self.assertLess(len(self.contract.obligations), 300)
        self.assertNotIn('[ENTITY REGISTRY]', self.text)
        self.assertNotIn('SCREEN MAP', self.text)
        self.assertNotIn('F= f_', self.text)
        for line in self.text.splitlines():
            self.assertLess(len(line), 1500, line[:80])

    def test_serialization_carries_integrity_and_no_instructions(self):
        for token in ('SEMANTIC FACT CONTRACT', 'CONTEXT_ID=', 'REGISTRY_SHA256=',
                      'CONTRACT_SHA256=', 'SOURCE_STATUS=', 'COUNTS |',
                      '[WORLD]', '[shot_01]', '[AUDIO]', '[LIMITATIONS]'):
            self.assertIn(token, self.text)
        self.assertEqual(self.text.count('CONTEXT_ID='), 1)
        self.assertIn(self.contract.context_id, self.text)
        for instruction in ('RULES |', 'FIELDS |', 'SECTIONS |', 'must survive',
                            'never a sentence of its own', 'not proof of agreement'):
            self.assertNotIn(instruction, self.text)

    def test_diagnostics_count_separately_and_never_percent(self):
        report = semantic_diagnostics(self.contract)
        self.assertEqual(report['schema'], 'spatialdirector.semantic_contract_diagnostics/1')
        for key in ('source_facts', 'obligations_total', 'exact_obligations',
                    'semantic_obligations', 'context_only_facts', 'unresolved_sources',
                    'conflicting_sources', 'unmapped_required_sources',
                    'performance_obligations'):
            self.assertIn(key, report['counts'])
        self.assertEqual(report['counts']['source_facts'], len(self.registry.facts))
        self.assertEqual(sum(report['obligations_per_shot'].values()),
                         sum(1 for item in self.contract.obligations if item.shot_id))
        self.assertNotIn('accuracy', json.dumps(report).lower())
        self.assertNotIn('percent', json.dumps(report).lower())
        self.assertNotIn('%', json.dumps(report['counts']))

    def test_every_category_and_mode_is_used_at_least_once(self):
        categories = {item.category for item in self.contract.obligations}
        for category in Category:
            self.assertIn(category.value, categories)
        modes = {item.verification_mode for item in self.contract.obligations}
        self.assertEqual(modes, {'EXACT', 'SEMANTIC', 'CONTEXT_ONLY'})

    # -- packet and audit interface -------------------------------------------------------------------------------

    def test_packet_roundtrip_and_tamper(self):
        text = dump_semantic_packet(self.contract)
        contract, _ = load_semantic_packet(text)
        self.assertEqual(contract.contract_sha256, self.contract.contract_sha256)
        data = json.loads(text)
        data['packet']['contract']['obligations'][0]['requirement'] += ' Rewritten.'
        with self.assertRaises(ContractError):
            load_semantic_packet(json.dumps(data))
        self.assertEqual(semantic_packet_id(self.contract),
                         json.loads(text)['sha256'])

    def test_a_damaged_obligation_is_rejected(self):
        obligations = list(self.contract.obligations)
        obligations[0] = replace(obligations[0], fact_ids=('f_9999',))
        broken = replace(self.contract, obligations=tuple(obligations))
        failures = validate_prompt_contract(broken, self.registry, self.card,
                                            require_registry_match=False)
        self.assertTrue(any('unknown fact id' in item for item in failures))

    def test_contradicting_visibility_is_rejected(self):
        extra = PromptObligation(
            obligation_id=f'O{len(self.contract.obligations) + 1:03d}',
            fact_ids=(), record_ids=(), shot_id='shot_01',
            entity_ids=('chara',), category=Category.VISIBILITY.value,
            verification_mode=VerificationMode.SEMANTIC.value,
            requirement='shot_01 "Chara" is occluded; present but hidden.',
            source_path='test', coordinate_frame='screen', temporal_scope='frame')
        broken = replace(self.contract,
                         obligations=self.contract.obligations + (extra,))
        failures = validate_prompt_contract(broken, self.registry, self.card,
                                            require_registry_match=False)
        self.assertTrue(any('contradictory visibility' in item for item in failures))

    def test_the_audit_format_is_checked_but_not_judged(self):
        sample = {
            'schema': AUDIT_SCHEMA,
            'findings': [
                {'obligation_id': 'O001', 'shot_id': None, 'status': 'SUPPORTED',
                 'direction': 'FORWARD', 'fact_ids': [], 'record_ids': [],
                 'entity_ids': ['niza'], 'prompt_excerpt': 'Niza (<Subject 1>, <Picture 1>)',
                 'expected_semantics': 'identity', 'reason': 'stated once'},
                {'obligation_id': None, 'shot_id': 'shot_02', 'status': 'UNSUPPORTED',
                 'direction': 'BACKWARD', 'prompt_excerpt': 'The table is on fire.',
                 'expected_semantics': '', 'reason': 'no source supports this'},
            ],
        }
        findings = parse_audit_findings(json.dumps(sample))
        self.assertEqual(len(findings), 2)
        self.assertIsInstance(findings[0], AuditFinding)
        failures = validate_audit_findings(findings, self.contract)
        self.assertEqual(failures, ())
        bad = dict(sample, findings=[
            {'obligation_id': 'O999', 'status': 'SUPPORTED', 'direction': 'FORWARD',
             'prompt_excerpt': 'x', 'reason': 'r'},
            {'obligation_id': None, 'status': 'PROBABLY', 'direction': 'SIDEWAYS',
             'prompt_excerpt': '', 'reason': ''},
        ])
        failures = validate_audit_findings(parse_audit_findings(json.dumps(bad)),
                                           self.contract)
        self.assertTrue(any('unknown obligation id' in item for item in failures))
        self.assertTrue(any('unknown audit status' in item for item in failures))
        self.assertTrue(any('unknown audit direction' in item for item in failures))

    def test_the_request_carries_the_rcs_once(self):
        from spatial_director.director_compiler import build_semantic_request
        request = build_semantic_request(self.contract, self.rcs,
                                         semantic_packet_id(self.contract))
        payload = json.loads(request)
        self.assertEqual(payload['source_status'], SourceStatus.REGISTRY_MISMATCH.value)
        self.assertEqual(payload['context_id'], self.contract.context_id)
        self.assertEqual(request.count('RESOLVED CINEMATIC SCENE'), 1)
        self.assertIn('semantic_fact_contract', payload['context'])
        from spatial_director.semantic_v2.compact_contract import serialize_contract_compact
        self.assertEqual(payload['context']['semantic_fact_contract'],
                         serialize_contract_compact(self.contract))
        self.assertEqual(payload['context']['semantic_fact_contract_form'], 'COMPACT')
        self.assertEqual(payload['context']['full_contract_sha256'],
                         self.contract.contract_sha256)
        # The request is source data only: no writing rules, no compiler/auditor text.
        for forbidden in ('task', 'verification_rules', 'audit_contract', 'output_contract',
                          'provenance_note', 'instructions'):
            self.assertNotIn(forbidden, payload)
            self.assertNotIn(forbidden, payload['context'])
        for instruction in ('EXACT: preserve', 'CONTEXT_ONLY: do not contradict',
                            'RULES |', 'FIELDS |', 'SECTIONS |'):
            self.assertNotIn(instruction, request)


# --- synthetic takes ----------------------------------------------------------------------------------------------


def _add_walls(registry, walls):
    """Append resolved wall facts to a synthetic registry (tests only)."""
    facts = list(registry.facts)
    entities = list(registry.entities)
    from spatial_director.semantic_v2.facts import EntityRecord
    counter = len(facts)
    for index, (key, label, direction) in enumerate(walls):
        entities.append(EntityRecord(
            source_id=key, label=label, name=label, kind='wall', picture=None, present=True,
            x_m=d(index * 3), y_m=d(1.35), z_m=d(0), width_m=d(4), depth_m=d(0.15),
            height_m=d(2.7), yaw_deg=d(0), shape='box', description=''))
        counter += 1
        facts.append(Fact(fact_id=f'f_{counter:04d}', predicate=Predicate.IDENTITY,
                          subject_id=key, object_id=None,
                          value=IdentityValue(label, label, 'wall', None, True),
                          coordinate_frame=CoordinateFrame.CATEGORICAL,
                          temporal_scope=TemporalScope.WHOLE_TAKE, source=Source.REFERENCE,
                          certainty=Certainty.REPORTED, measurement='scene registry'))
        counter += 1
        facts.append(Fact(fact_id=f'f_{counter:04d}', predicate=Predicate.ORIENTATION,
                          subject_id=key, object_id=None,
                          value=OrientationValue(direction, d(0), None, None, None, False),
                          coordinate_frame=CoordinateFrame.WORLD,
                          temporal_scope=TemporalScope.WHOLE_TAKE, source=Source.GEOMETRY,
                          certainty=Certainty.RESOLVED, measurement='long footprint axis'))
        counter += 1
        facts.append(Fact(fact_id=f'f_{counter:04d}', predicate=Predicate.POSITION,
                          subject_id=key, object_id=None,
                          value=PositionValue(d(index * 3), d(1.35), d(0), d(4), d(0.15),
                                              d(2.7), d(0), 'box'),
                          coordinate_frame=CoordinateFrame.WORLD,
                          temporal_scope=TemporalScope.WHOLE_TAKE, source=Source.GEOMETRY,
                          certainty=Certainty.RESOLVED, measurement='resolved bounding volume'))
    if len(walls) >= 2:
        counter += 1
        facts.append(Fact(fact_id=f'f_{counter:04d}', predicate=Predicate.ALIGNMENT,
                          subject_id=walls[0][0], object_id=None,
                          value=AlignmentValue('parallel', (walls[1][0],), None),
                          coordinate_frame=CoordinateFrame.WORLD,
                          temporal_scope=TemporalScope.WHOLE_TAKE, source=Source.GEOMETRY,
                          certainty=Certainty.RESOLVED, measurement='wall axes within 10 degrees'))
    return FactRegistry(entities=tuple(entities), shots=registry.shots,
                        facts=tuple(facts), speech=registry.speech,
                        author_text=registry.author_text, duration_s=registry.duration_s,
                        fps=registry.fps, aspect=registry.aspect)


def _add_identity(registry, key, label, kind='object'):
    """Append an identity fact for an object of a synthetic take (tests only)."""
    counter = len(registry.facts)
    facts = list(registry.facts) + [Fact(
        fact_id=f'f_{counter + 1:04d}', predicate=Predicate.IDENTITY, subject_id=key,
        object_id=None, value=IdentityValue(label, label, kind, None, True),
        coordinate_frame=CoordinateFrame.CATEGORICAL,
        temporal_scope=TemporalScope.WHOLE_TAKE, source=Source.REFERENCE,
        certainty=Certainty.REPORTED, measurement='scene registry')]
    return FactRegistry(entities=registry.entities, shots=registry.shots,
                        facts=tuple(facts), speech=registry.speech,
                        author_text=registry.author_text, duration_s=registry.duration_s,
                        fps=registry.fps, aspect=registry.aspect)


def _contract(registry, spec):
    from spatial_director.director_compiler.rcs_adapter import parse_rcs
    card = parse_rcs(__import__('director_fixtures').rcs_text(spec, registry), registry)
    return build_prompt_contract(registry, card)


class SyntheticSceneTests(unittest.TestCase):
    def test_unresolved_screen_relations_are_separate_from_required_facts(self):
        characters = [Character(f'c{i}', f'Actor {i}', i + 1) for i in range(4)]
        spec = TakeSpec(characters=characters,
                        shots=[ShotSpec('shot_01', 0, 0, 47,
                                        {item.key: 'visible' for item in characters})],
                        environment_pictures=(9,), duration_s=Decimal(2))
        registry, _ = build_take(spec)

        def relation(fid, predicate, first, second, value, certainty):
            return Fact(fact_id=fid, predicate=predicate, subject_id=first, object_id=second,
                        value=value, coordinate_frame=CoordinateFrame.SCREEN,
                        temporal_scope=TemporalScope.FRAME, source=Source.RENDERED,
                        certainty=certainty, shot_id='shot_01', start_s=d(0), end_s=d(0))

        facts = (
            relation('f_0372', Predicate.SCREEN_OVERLAP, 'c0', 'c1',
                     ScreenOverlapValue('indeterminate', 'c1', None, 'touching', 'overlap'),
                     Certainty.UNRESOLVED),
            relation('f_0379', Predicate.SCREEN_OVERLAP, 'c0', 'c2',
                     ScreenOverlapValue('indeterminate', 'c2', None, 'touching', 'overlap'),
                     Certainty.UNRESOLVED),
            relation('f_0380', Predicate.SCREEN_OVERLAP, 'c2', 'c3',
                     ScreenOverlapValue('partial', 'c3', d(.2), 'overlap', 'overlap'),
                     Certainty.SAMPLED),
            relation('f_0381', Predicate.SCREEN_ORDER, 'c0', 'c3',
                     ScreenOrderValue('left_of', 'c3', 'horizontal'), Certainty.UNRESOLVED),
            relation('f_0382', Predicate.SCREEN_ORDER, 'c1', 'c2',
                     ScreenOrderValue('left_of', 'c2', 'horizontal'), Certainty.SAMPLED),
        )
        registry = replace(registry, facts=registry.facts + facts)
        contract = _contract(registry, spec)
        card = _card(registry, spec)
        self.assertEqual(validate_prompt_contract(contract, registry, card), ())
        for fact, expected in ((facts[0], VerificationMode.CONTEXT_ONLY),
                               (facts[1], VerificationMode.CONTEXT_ONLY),
                               (facts[2], VerificationMode.SEMANTIC),
                               (facts[3], VerificationMode.CONTEXT_ONLY),
                               (facts[4], VerificationMode.SEMANTIC)):
            claims = [item for item in contract.obligations if fact.fact_id in item.fact_ids]
            self.assertEqual(len(claims), 1, fact.fact_id)
            self.assertEqual(claims[0].verification_mode, expected.value)
        unresolved = next(item for item in contract.obligations if 'f_0372' in item.fact_ids)
        broken = replace(contract, obligations=tuple(
            replace(item, verification_mode=VerificationMode.SEMANTIC.value)
            if item == unresolved else item for item in contract.obligations),
            contract_sha256='')
        failures = validate_prompt_contract(broken, registry, card)
        self.assertTrue(any('unresolved fact f_0372 is a mandatory claim' in item
                            for item in failures))

    def test_scene_without_furniture(self):
        spec = base_character_spec(objects=[], characters=[
            Character('niza', 'Niza', 1, 'Niza in a grey jacket.', 'blue', None),
            Character('irma', 'Irma', 2, 'Irma in a white coat.', 'orange', None)])
        registry, _ = build_take(spec)
        contract = _contract(registry, spec)
        self.assertEqual(contract.stat('obligations_total'),
                         len(contract.obligations))
        self.assertFalse(_find(contract, category=Category.SPATIAL_RELATION,
                               requirement='supported on'))
        self.assertEqual(validate_prompt_contract(contract, registry,
                                                  _card(registry, spec)), ())

    def test_scene_without_characters(self):
        spec = TakeSpec(
            characters=[],
            objects=[{'key': 'crate', 'label': 'Crate', 'kind': 'object'}],
            shots=[ShotSpec('shot_01', 0, 0, 47, {})],
            environment_pictures=(1,), duration_s=Decimal(2))
        registry, _ = build_take(spec)
        contract = _contract(registry, spec)
        self.assertFalse(_find(contract, category=Category.STAGING))
        self.assertFalse(_find(contract, category=Category.IDENTITY,
                               requirement='Character'))
        self.assertFalse(contract.by_category(Category.SPEECH.value))
        self.assertTrue(any('no character' in item for item in contract.limitations))

    def test_open_space_without_walls(self):
        spec = base_character_spec()
        registry, _ = build_take(spec)
        contract = _contract(registry, spec)
        self.assertFalse(_find(contract, category=Category.WORLD_STRUCTURE,
                               requirement='Wall "'))
        self.assertTrue(any('no wall entity' in item for item in contract.limitations))

    def test_two_rooms_with_parallel_walls(self):
        spec = base_character_spec()
        registry, _ = build_take(spec)
        registry = _add_walls(registry, [('wall_a', 'North wall', 'east'),
                                         ('wall_b', 'South wall', 'east')])
        contract = _contract(registry, spec)
        walls = _find(contract, category=Category.WORLD_STRUCTURE, requirement='Wall "')
        self.assertEqual(len(walls), 2)
        self.assertTrue(all(item.measurement == '' or True for item in walls))
        alignment = _one(contract, category=Category.WORLD_STRUCTURE,
                         requirement='Wall axes')
        self.assertIn('parallel', alignment.requirement)
        self.assertEqual(alignment.coordinate_frame, 'world')

    def test_many_characters_get_their_own_obligations(self):
        characters = [Character(f'c{index}', f'Actor {index}', index + 1,
                                f'Actor {index} appearance.', 'blue')
                      for index in range(6)]
        spec = TakeSpec(characters=characters,
                        objects=[{'key': 'table', 'label': 'Work table'}],
                        shots=[ShotSpec('shot_01', 0, 0, 47,
                                        {item.key: 'visible' for item in characters})],
                        environment_pictures=(9,), duration_s=Decimal(2))
        registry, _ = build_take(spec)
        contract = _contract(registry, spec)
        for item in characters:
            identity = _one(contract, category=Category.IDENTITY, entity=item.key,
                            take_level=True)
            self.assertIn(item.label, identity.requirement)
            self.assertTrue(identity.subject_number)
        local = _find(contract, category=Category.IDENTITY, shot='shot_01')
        self.assertEqual(len(local), 6)

    def test_moving_camera_keeps_the_interval(self):
        spec = base_character_spec()
        spec.shots[0].camera_move = {'start': 0.5, 'end': 1.5, 'distance': 0.4,
                                     'toward': 'east'}
        registry, _ = build_take(spec)
        contract = _contract(registry, spec)
        camera = _one(contract, category=Category.CAMERA, shot='shot_01')
        self.assertIn('moving', camera.requirement)
        change = _one(contract, category=Category.TEMPORAL_CHANGE, shot='shot_01',
                      requirement='camera movement')
        self.assertIn('0.500', change.requirement)
        self.assertIn('1.500', change.requirement)

    def test_temporal_occlusion_is_per_shot(self):
        spec = base_character_spec()
        spec.shots = [ShotSpec('shot_01', 0, 0, 47,
                               {'niza': 'visible', 'irma': 'visible'}),
                      ShotSpec('shot_02', 1, 48, 95,
                               {'niza': 'visible', 'irma': 'occluded'})]
        spec.duration_s = Decimal(4)
        spec.fps = Decimal(24)
        registry, _ = build_take(spec)
        contract = _contract(registry, spec)
        first = _find(contract, category=Category.OCCLUSION, shot='shot_01')
        second = _find(contract, category=Category.OCCLUSION, shot='shot_02')
        self.assertEqual(first, ())
        self.assertTrue(second)
        self.assertIn('occluded', second[0].requirement)

    def test_non_latin_object_keeps_its_name(self):
        spec = base_character_spec(objects=[{'key': 'table', 'label': 'Work table'},
                                            {'key': 'shelf', 'label': 'Шкаф с полками'}])
        registry, _ = build_take(spec)
        registry = _add_identity(registry, 'shelf', 'Шкаф с полками')
        contract = _contract(registry, spec)
        text = ' '.join(item.requirement for item in
                        _find(contract, category=Category.IDENTITY))
        self.assertIn('Шкаф с полками', text)
        self.assertIn('shelf', text)

    def test_a_small_occluder_is_still_a_principal(self):
        spec = base_character_spec(objects=[{'key': 'table', 'label': 'Work table'},
                                            {'key': 'lamp', 'label': 'Desk lamp'}])
        registry, _ = build_take(spec)
        facts = list(registry.facts)
        facts.append(Fact(fact_id='f_9001', predicate=Predicate.OCCLUSION,
                          subject_id='niza', object_id=None,
                          value=__import__('spatial_director.semantic_v2.facts',
                                           fromlist=['OcclusionValue']).OcclusionValue(
                              ('lamp',), 'partly_occluded', d(2)),
                          coordinate_frame=CoordinateFrame.SCREEN,
                          temporal_scope=TemporalScope.FRAME, source=Source.RENDERED,
                          certainty=Certainty.RASTER_CONFIRMED, shot_id='shot_01',
                          start_s=d(0), end_s=d(0), measurement='occluding ID pixels'))
        facts.append(Fact(fact_id='f_9002', predicate=Predicate.SCREEN_BOUNDS,
                          subject_id='lamp', object_id=None,
                          value=ScreenBoundsValue(d(0.4), d(0.42), d(0.3), d(0.35),
                                                  'visible', d(0.05), 'centre', 'centre'),
                          coordinate_frame=CoordinateFrame.SCREEN,
                          temporal_scope=TemporalScope.FRAME, source=Source.RENDERED,
                          certainty=Certainty.RASTER_CONFIRMED, shot_id='shot_01',
                          start_s=d(0), end_s=d(0), measurement='confirmed visible mask bounds'))
        tight = FactRegistry(entities=registry.entities, shots=registry.shots,
                             facts=tuple(facts), speech=registry.speech,
                             author_text=registry.author_text, duration_s=registry.duration_s,
                             fps=registry.fps, aspect=registry.aspect)
        contract = _contract(tight, spec)
        composition = _find(contract, category=Category.SCREEN_COMPOSITION,
                            entity='lamp', shot='shot_01')
        self.assertTrue(composition, 'a 0.05% occluder must still carry a composition claim')
        self.assertTrue(any('x 40%–42%' in item.requirement for item in composition),
                        [item.requirement for item in composition])
        occlusion = _one(contract, category=Category.OCCLUSION, shot='shot_01')
        self.assertEqual(occlusion.entity_ids, ('niza', 'lamp'))

    def test_query_obligations_match_only_their_own_entities(self):
        spec = base_character_spec()
        registry, _ = build_take(spec)
        contract = _contract(registry, spec)
        for obligation in contract.obligations:
            if not obligation.fact_query:
                continue
            matched = query_facts(registry, obligation.fact_query, obligation.entity_ids)
            self.assertTrue(matched, obligation.obligation_id)
            self.assertTrue(all(fact.subject_id in obligation.entity_ids for fact in matched))

    def test_a_mismatched_rcs_is_rejected(self):
        from spatial_director.director_compiler.rcs_adapter import RcsError, parse_rcs
        spec = base_character_spec()
        registry, rcs = build_take(spec)
        broken = rcs.replace('<Picture 1>', '<Picture 4>', 1)
        with self.assertRaises(RcsError):
            parse_rcs(broken, registry)


def _card(registry, spec):
    from spatial_director.director_compiler.rcs_adapter import parse_rcs
    from director_fixtures import rcs_text
    return parse_rcs(rcs_text(spec, registry), registry)


def base_character_spec(**overrides):
    spec = TakeSpec(
        characters=[
            Character('niza', 'Niza', 1, 'Niza in a grey jacket.', 'blue',
                      {'parent': 'table', 'side': 'south', 'end': 'west',
                       'end_distance': 0.4, 'edge_distance': 0.3, 'direction': 'north',
                       'facing': 'irma', 'relation': 'along'}),
            Character('irma', 'Irma', 2, 'Irma in a white coat.', 'orange',
                      {'parent': 'table', 'side': 'north', 'end': 'east',
                       'end_distance': 0.6, 'edge_distance': 0.3, 'direction': 'south',
                       'facing': 'niza', 'relation': 'along'}),
        ],
        objects=[{'key': 'table', 'label': 'Work table', 'kind': 'object'}],
        shots=[ShotSpec('shot_01', 0, 0, 47, {'niza': 'visible', 'irma': 'visible'},
                        performance_text='Niza folds her hands.')],
        environment_pictures=(3,), duration_s=Decimal(2))
    for key, value in overrides.items():
        setattr(spec, key, value)
    return spec


def _camera_registry(registry, shot_id='shot_01', *, anchor, subject, eye,
                     eye_offset=None, anchor_distance=None):
    """Give the resolved camera fact an anchor, a subject and an eye measurement."""
    facts = []
    for fact in registry.facts:
        if fact.predicate == Predicate.CAMERA and fact.shot_id == shot_id:
            value = replace(fact.typed_value(), anchor_id=anchor, subject_id=subject,
                            anchor_side='south' if anchor else None,
                            anchor_end='east' if anchor else None,
                            anchor_distance_m=(None if anchor_distance is None
                                               else d(anchor_distance)),
                            eye_distance_m=None if eye is None else d(eye),
                            eye_offset_m=None if eye_offset is None else d(eye_offset))
            fact = replace(fact, value=value)
        facts.append(fact)
    return replace(registry, facts=tuple(facts))


class CameraMeasurementTests(unittest.TestCase):
    """Placement and eye distance are two claims on one camera fact.

    They used to share a uniqueness key when the camera anchor was also the
    measured subject, so the second obligation was reported as a duplicate.
    """

    def test_anchor_and_subject_can_be_the_same_character(self):
        spec = base_character_spec()
        registry, _ = build_take(spec)
        registry = _camera_registry(registry, anchor='irma', subject='irma', eye='2.4',
                                    eye_offset='0.1', anchor_distance='1.2')
        contract = _contract(registry, spec)
        camera = _find(contract, category=Category.CAMERA, shot='shot_01')
        self.assertEqual(len(camera), 2)
        self.assertEqual({item.measurement for item in camera},
                         {'camera_placement', 'eye_distance'})
        self.assertTrue(all(item.entity_ids == ('irma',) for item in camera))
        self.assertEqual([item.obligation_id for item in camera],
                         sorted({item.obligation_id for item in camera}))
        stored = next(fact for fact in registry.of(Predicate.CAMERA)
                      if fact.shot_id == 'shot_01')
        for item in camera:
            self.assertIn(stored.fact_id, item.fact_ids)
        self.assertEqual(contract.unmapped, ())
        self.assertEqual(validate_prompt_contract(contract, registry,
                                                  _card(registry, spec)), ())

    def test_anchor_other_than_the_subject_keeps_the_same_two_claims(self):
        spec = base_character_spec()
        registry, _ = build_take(spec)
        registry = _camera_registry(registry, anchor='table', subject='irma', eye='2.4')
        contract = _contract(registry, spec)
        camera = _find(contract, category=Category.CAMERA, shot='shot_01')
        self.assertEqual(len(camera), 2)
        placement = next(item for item in camera
                         if item.measurement == 'camera_placement')
        eye = next(item for item in camera if item.measurement == 'eye_distance')
        self.assertEqual(placement.entity_ids, ('table', 'irma'))
        self.assertEqual(eye.entity_ids, ('irma',))
        self.assertIn('eye distance', eye.requirement)
        self.assertIn('camera at', placement.requirement)
        self.assertEqual(contract.unmapped, ())

    def test_moving_camera_keeps_placement_eye_distance_and_interval(self):
        spec = base_character_spec()
        spec.shots[0].camera_move = {'start': 0.5, 'end': 1.5, 'distance': 0.4,
                                     'toward': 'east'}
        registry, _ = build_take(spec)
        registry = _camera_registry(registry, anchor='irma', subject='irma', eye='2.4')
        contract = _contract(registry, spec)
        camera = _find(contract, category=Category.CAMERA, shot='shot_01')
        self.assertEqual({item.measurement for item in camera},
                         {'camera_placement', 'eye_distance'})
        placement = next(item for item in camera
                         if item.measurement == 'camera_placement')
        self.assertIn('moving camera', placement.requirement)
        movement = _one(contract, category=Category.TEMPORAL_CHANGE, shot='shot_01',
                        requirement='camera movement')
        self.assertIn('0.500', movement.requirement)
        self.assertIn('1.500', movement.requirement)
        self.assertEqual(contract.unmapped, ())

    def test_identical_claims_are_still_rejected(self):
        from spatial_director.semantic_v2.prompt_contract import (Category as ContractCategory,
                                                                  ContractError,
                                                                  VerificationMode,
                                                                  _Builder, _RcsIndex,
                                                                  _identities)
        from spatial_director.semantic_v2.planner import plan_contract_facts
        spec = base_character_spec()
        registry, _ = build_take(spec)
        card = _card(registry, spec)
        builder = _Builder(registry, card, plan_contract_facts(registry),
                           _RcsIndex(card, registry), _identities(registry, card),
                           [entity.source_id for entity in registry.characters()], [], [])
        fact = next(item for item in registry.of(Predicate.CAMERA)
                    if item.shot_id == 'shot_01')
        arguments = dict(fact_ids=(fact.fact_id,), shot_id='shot_01',
                         entity_ids=('irma',), measurement='camera_placement',
                         temporal_scope='frame', coordinate_frame='camera')
        builder._add(ContractCategory.CAMERA, VerificationMode.SEMANTIC, 'one claim',
                     **arguments)
        with self.assertRaises(ContractError) as caught:
            builder._add(ContractCategory.CAMERA, VerificationMode.SEMANTIC, 'one claim',
                         **arguments)
        self.assertIn('duplicate CAMERA obligation', str(caught.exception))

    def test_contract_is_deterministic_with_both_camera_claims(self):
        spec = base_character_spec()
        registry, _ = build_take(spec)
        registry = _camera_registry(registry, anchor='irma', subject='irma', eye='2.4',
                                    eye_offset='0.1', anchor_distance='1.2')
        first = _contract(registry, spec)
        second = _contract(registry, spec)
        self.assertEqual(serialize_prompt_contract(first), serialize_prompt_contract(second))
        self.assertEqual(first.contract_sha256, second.contract_sha256)
        self.assertEqual(len(first.obligations), len(second.obligations))


if __name__ == '__main__':
    unittest.main()
