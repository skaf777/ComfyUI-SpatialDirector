"""End-to-end Semantic Compiler V2.0 pipeline."""
from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
import hashlib
import json

from . import SCHEMA
from .assembly import (AssemblyError, PerformanceView, assemble, subject_fragments,
                       video_fragment)
from .author import (AuthorError, environment as author_environment, require_likeness,
                     staging_conflicts, take_directions)
from .contract import ContractError, digest, parse_contract
from .editor import render_additions, validate_additions
from .facts import FactRegistry
from .manifest import Manifest, ManifestError, build_manifest
from .planner import FactPlan, plan_facts
from .realize import ClaimError, RealizationError, Realizer, audit_claims
from .validator import SemanticValidationError, validate


class SemanticCompileError(ValueError):
    """Compilation stopped because a mandatory fact could not be preserved."""


@dataclass(frozen=True)
class CompileResult:
    prompt: str
    manifest: Manifest
    diagnostics: tuple[str, ...]
    status: str
    registry_sha256: str
    prompt_sha256: str
    plan: FactPlan
    editor_diagnostics: tuple[str, ...] = ()


def _take_facts(registry: FactRegistry):
    from ..h3_compiler.ir import Entity, ShotFacts, SpeechEvent, TakeFacts
    entities = tuple(Entity(entity.source_id, entity.name, entity.kind, entity.picture,
                            None, 0) for entity in registry.entities)
    shots = tuple(ShotFacts(shot.shot_id, shot.start_s, shot.end_s, 0, ())
                  for shot in registry.shots)
    speech = tuple(SpeechEvent(event.event_id, event.actor_id, event.picture, event.language,
                               event.text, event.start_s, event.end_s, event.source_quote)
                   for event in registry.speech)
    return TakeFacts(entities, (), shots, registry.author_text, '', (),
                     speech_events=speech if registry.speech else None,
                     speech_complete=registry.speech_complete,
                     speech_unresolved=registry.speech_unresolved, scene_type=registry.scene_type)


def _performance(registry: FactRegistry, visible, performance_json: str) -> tuple[PerformanceView, tuple[str, ...], object]:
    raw = {}
    if performance_json and performance_json.strip():
        try:
            raw = json.loads(performance_json)
        except (TypeError, json.JSONDecodeError) as exc:
            raise SemanticCompileError('PERFORMANCE_JSON is not valid JSON') from exc
        if not isinstance(raw, dict):
            raise SemanticCompileError('PERFORMANCE_JSON must be an object')
        raw = dict(raw)
        declared_additions = raw.pop('artistic_additions', [])
        from ..h3_compiler.ir import CompileError
        from ..h3_compiler.performance import validate_candidate_performance
        try:
            data = validate_candidate_performance(json.dumps(raw), _take_facts(registry))
        except CompileError as exc:
            raise SemanticCompileError(str(exc)) from exc
        appearances = {item['entity_id']: item for item in data.appearances}
        delivery = {(item['actor_id'], Decimal(item['start_s'])): item.get('delivery', '')
                    for item in raw.get('dialogue', []) if isinstance(item, dict)}
        dialogue = tuple((actor, language, text, start, end,
                          delivery.get((actor, start), ''), '')
                         for actor, language, text, start, end in data.dialogue)
        view = PerformanceView(appearances, data.environment, dialogue, tuple(data.events),
                               data.soundscape, data.music)
        return view, tuple(data.manual_review), declared_additions
    likeness = require_likeness(registry, visible)
    environment = author_environment(registry)
    if environment is None:
        environment = {'description': ('The physical room and its materials as shown in the reference Pictures.'
                                       if registry.scene_type == 'INTERIOR' else
                                       'The scene and its materials as shown in the reference Pictures.'),
                       'source_quote': ''}
    dialogue = tuple((item.actor_id, item.language, item.text, item.start_s, item.end_s,
                      '', item.source_quote or '')
                     for item in registry.speech)
    directions = take_directions(registry)
    review = staging_conflicts(registry)
    return (PerformanceView(likeness, environment, dialogue, (), None, None, directions),
            review, [])


def compile_registry(registry: FactRegistry, performance_json: str = '', additions=None,
                     labels=None) -> CompileResult:
    if registry.speech_complete is False:
        detail = '; '.join(registry.speech_unresolved) or 'unresolved speech lines'
        raise SemanticCompileError('structured speech block is incomplete: ' + detail)
    plan = plan_facts(registry)
    report = validate(plan)
    if report.errors:
        raise SemanticCompileError('; '.join(report.errors))
    realization = Realizer(plan, labels).realize()
    try:
        performance, review, declared_additions = _performance(
            registry, realization.visible_characters, performance_json)
    except AuthorError as exc:
        raise SemanticCompileError(str(exc)) from exc
    try:
        fragments = subject_fragments(realization, performance, registry) + realization.fragments
    except AssemblyError as exc:
        raise SemanticCompileError(str(exc)) from exc
    fragments = fragments + (video_fragment(registry.scene_type),)
    realization = replace(realization, fragments=fragments)
    spatial_fragments = tuple(fragment for fragment in fragments
                              if fragment.template_id not in
                              ('subject_definition_v1', 'environment_definition_v1',
                               'video_reference_v1'))
    try:
        audit_claims(spatial_fragments, registry)
    except ClaimError as exc:
        raise SemanticCompileError(str(exc)) from exc
    manifest = build_manifest(fragments, plan)
    if manifest.coverage.get('missing_required'):
        raise SemanticCompileError('required facts have no realization: ' +
                                   ', '.join(manifest.coverage['missing_required']))
    if additions is None:
        additions = declared_additions
    valid, editor_diagnostics = validate_additions(additions, registry)
    by_shot, render_diagnostics = render_additions(valid, registry)
    editor_diagnostics = tuple(editor_diagnostics) + tuple(render_diagnostics)
    try:
        prompt, assembly_diagnostics = assemble(realization, registry, manifest, performance,
                                                by_shot, editor_diagnostics)
    except (AssemblyError, ManifestError) as exc:
        raise SemanticCompileError(str(exc)) from exc
    diagnostics = tuple(registry.diagnostics) + report.warnings + tuple(review)
    diagnostics = diagnostics + tuple(assembly_diagnostics)
    return CompileResult(prompt=prompt, manifest=manifest, diagnostics=diagnostics,
                         status='PASS', registry_sha256=digest(registry),
                         prompt_sha256=hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
                         plan=plan, editor_diagnostics=tuple(editor_diagnostics))


def compile_contract(contract_text: str, performance_json: str = '', additions=None,
                     labels=None) -> CompileResult:
    try:
        parsed = parse_contract(contract_text)
    except ContractError as exc:
        raise SemanticCompileError(str(exc)) from exc
    return compile_registry(parsed.registry, performance_json, additions, labels)
