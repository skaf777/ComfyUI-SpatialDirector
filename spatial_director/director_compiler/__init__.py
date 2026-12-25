"""SpatialDirector Director Compiler.

Two small nodes sit around the existing DeepSeek integration:

``SpatialDirector Director Input``   RCS + SPATIAL_FACTS_JSON -> request + packet
``SpatialDirector Director Compiler`` packet + response -> six-field H3 prompt

Nothing in this package re-projects, re-renders or re-decides the scene.  The
spatial layer is frozen before the request is built.
"""
from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
import hashlib

from .assembler import assemble_h3, assembly_trace, protected_fragments, verify_protected
from .contracts import (DIAGNOSTICS_SCHEMA, HEADINGS, PACKET_SCHEMA, REQUEST_SCHEMA,
                        RESPONSE_SCHEMA, DirectorError, DirectorPacket, PerformanceEvent,
                        PerformanceSource, ProtectedShot, SpeechBinding, SubjectBinding,
                        ValidatedPerformance, dump_packet, format_seconds, load_packet,
                        packet_id)
from .director_request import (build_director_request, build_placeholder_request,
                               build_request_payload, build_semantic_request)
from .final_validation import (FINAL_VALIDATION_SCHEMA, FinalPromptError, FinalPromptReport,
                               Finding, context_from_contract, finalize_h3_prompt,
                               looks_like_final_prompt, prompt_context, repair_final_prompt,
                               validate_final_prompt)
from .identity_normalizer import (IDENTITY_NORMALIZATION_SCHEMA, IdentityBinding,
                                  IdentityFinding, IdentityMention, IdentityNormalizerError,
                                  SubjectDeclaration, build_identity_registry,
                                  collect_identity_mentions, normalize_identities,
                                  parse_subject_declarations, validate_identity_bindings)
from .performance import PerformanceError, validate_performance
from .placeholders import (PLACEHOLDER_DIAGNOSTICS_SCHEMA, PLACEHOLDER_DRAFT_SCHEMA,
                           PLACEHOLDER_PACKET_SCHEMA, PLACEHOLDER_REQUEST_SCHEMA,
                           PLACEHOLDER_VERSION, PlaceholderDraft, PlaceholderError,
                           PlaceholderPacket, ProtectedFragment, build_protected_packet,
                           coverage_report, dump_protected_packet, expand_placeholders,
                           load_protected_packet, looks_like_protected_packet, packet_trace,
                           parse_placeholder_draft, placeholder_packet_id,
                           validate_expanded_prompt, validate_placeholder_usage)
from .rcs_adapter import (RcsContextRecord, ResolvedSceneCard, RcsError,
                          context_header, declared_counts, parse_context_records, parse_rcs)
from .spatial_writer import ProtectedScene, build_protected_scene
from .speech_assembly import (SpeechAssemblyError, SpeechPlan, build_speech_plan, expand_speech_slots,
                              format_h3_time, render_speech_continuation, render_speech_event,
                              skill_section, speech_command_payload, speech_slot,
                              verify_compiled_speech)
from .speech_ir import (SPEECH_IR_VERSION, SpeechIRError, deserialize_typed_speech,
                        is_typed_speech_spec, speech_ir_document, speech_ir_events)
from ..semantic_v2.prompt_contract import (ContractError as SemanticContractError,
                                          build_prompt_contract, dump_semantic_packet,
                                          looks_like_semantic_packet, load_semantic_packet,
                                          semantic_diagnostics, serialize_prompt_contract,
                                          validate_prompt_contract)

__all__ = [
    'DIAGNOSTICS_SCHEMA', 'HEADINGS', 'PACKET_SCHEMA', 'REQUEST_SCHEMA', 'RESPONSE_SCHEMA',
    'PLACEHOLDER_DIAGNOSTICS_SCHEMA', 'PLACEHOLDER_DRAFT_SCHEMA', 'PLACEHOLDER_PACKET_SCHEMA',
    'PLACEHOLDER_REQUEST_SCHEMA', 'PLACEHOLDER_VERSION', 'FINAL_VALIDATION_SCHEMA',
    'DirectorError', 'DirectorPacket', 'FinalPromptError', 'FinalPromptReport', 'Finding',
    'PerformanceError', 'PerformanceEvent',
    'PerformanceSource', 'PlaceholderDraft', 'PlaceholderError', 'PlaceholderPacket',
    'ProtectedFragment', 'ProtectedScene', 'ProtectedShot', 'RcsError', 'RcsContextRecord',
    'ResolvedSceneCard', 'SpeechBinding', 'SubjectBinding', 'ValidatedPerformance', 'assemble_h3',
    'assembly_trace', 'build_director_request', 'build_packet', 'build_placeholder_request',
    'build_protected_packet', 'build_protected_scene', 'build_request_payload',
    'build_semantic_packet', 'build_semantic_request', 'context_header', 'coverage_report',
    'dump_packet', 'dump_protected_packet', 'dump_semantic_packet',
    'expand_placeholders', 'format_seconds', 'load_packet', 'load_protected_packet',
    'load_semantic_packet', 'looks_like_protected_packet', 'looks_like_semantic_packet',
    'looks_like_final_prompt', 'finalize_h3_prompt', 'repair_final_prompt',
    'validate_final_prompt', 'prompt_context', 'context_from_contract',
    'packet_id', 'packet_trace', 'parse_context_records',
    'parse_placeholder_draft', 'parse_rcs', 'placeholder_packet_id', 'protected_fragments',
    'semantic_diagnostics', 'validate_expanded_prompt', 'validate_performance',
    'validate_placeholder_usage', 'verify_protected',
    'IDENTITY_NORMALIZATION_SCHEMA', 'IdentityBinding', 'IdentityFinding', 'IdentityMention',
    'IdentityNormalizerError', 'SubjectDeclaration', 'build_identity_registry',
    'collect_identity_mentions', 'normalize_identities', 'parse_subject_declarations',
    'validate_identity_bindings',
    'SPEECH_IR_VERSION', 'SpeechAssemblyError', 'SpeechIRError', 'SpeechPlan',
    'build_speech_plan', 'deserialize_typed_speech', 'expand_speech_slots', 'format_h3_time',
    'is_typed_speech_spec', 'render_speech_continuation', 'render_speech_event',
    'skill_section', 'speech_command_payload', 'speech_ir_document', 'speech_ir_events',
    'speech_slot', 'verify_compiled_speech',
]


def _protected_characters(scene: ProtectedScene) -> int:
    total = len(scene.world_text) + len(scene.environment_text)
    for shot in scene.shots:
        total += (len(shot.camera_text) + len(shot.cast_text) + len(shot.composition_text) +
                  len(shot.changes_text))
    total += sum(len(record.text) for record in scene.speech)
    return total


def build_packet(rcs_text: str, facts_text: str) -> tuple[DirectorPacket, str]:
    """Resolve DIRECTOR_PACKET and DIRECTOR_REQUEST from the two Render outputs."""
    registry, card, packet = _resolve_sources(rcs_text, facts_text)
    request = build_director_request(packet)
    # The request length is stable under the final digest because the digest has a
    # fixed width; record it, then rebuild both from the final packet body.
    packet = replace(packet, stats=packet.stats + (
        ('director_request_characters', len(request)),))
    return packet, build_director_request(packet)


def _resolve_sources(rcs_text: str, facts_text: str):
    """Parse both Render outputs once and prove that they describe the same take."""
    from ..semantic_v2.contract import ContractError, parse_contract
    try:
        parsed = parse_contract(facts_text)
    except ContractError as exc:
        raise DirectorError(f'SPATIAL_FACTS_JSON rejected: {exc}') from exc
    registry = parsed.registry
    if not registry.speech_complete:
        raise DirectorError('structured speech is incomplete: ' +
                            ('; '.join(registry.speech_unresolved) or 'contract marked incomplete'))
    from ..semantic_v2.structured_context_adapter import card_from_sources
    try:
        card = card_from_sources(parsed, rcs_text)
    except ContractError as exc:
        raise DirectorError(f'SPATIAL_FACTS_JSON rejected: {exc}') from exc
    if card is None:
        card = parse_rcs(rcs_text, registry)
    _same_run(card, registry, rcs_text, require_context=False)
    scene = build_protected_scene(registry, card)
    picture_delivery = None
    if getattr(card, 'structured', False):
        from .delivery_guard import _environment_bindings
        owners = [{'entity_id': entity.source_id, 'label': entity.label, 'kind': entity.kind,
                   'picture': entity.picture, 'description': entity.description}
                  for entity in registry.entities if entity.kind == 'placeholder' and entity.picture is not None]
        shots = [{'number': shot.number, 'environment_bindings': _environment_bindings(registry, shot.shot_id)}
                 for shot in card.shots]
        if owners or any(shot['environment_bindings'] for shot in shots):
            picture_delivery = {'transport': {}, 'reference_owners': owners, 'shots': shots}
    packet = DirectorPacket(
        schema=PACKET_SCHEMA,
        registry_sha256=parsed.sha256,
        rcs_sha256=hashlib.sha256(rcs_text.encode('utf-8')).hexdigest(),
        duration_s=Decimal(registry.duration_s),
        fps=Decimal(registry.fps),
        aspect=str(registry.aspect),
        world_text=scene.world_text,
        environment_text=scene.environment_text,
        staging_summary=scene.staging_summary,
        subjects=scene.subjects,
        environment_subject_number=scene.environment_subject_number,
        environment_pictures=scene.environment_pictures,
        shots=scene.shots,
        speech=scene.speech,
        performance_sources=scene.performance_sources,
        entities=scene.entities,
        soundscape_text=scene.soundscape_text,
        music_text=scene.music_text,
        video_number=scene.video_number,
        diagnostics=tuple(scene.diagnostics) + tuple(registry.diagnostics),
        stats=tuple(scene.stats) + (
            ('rcs_characters', len(rcs_text)),
            ('protected_characters', _protected_characters(scene)),
            ('registry_characters', len(facts_text)),
        ),
        trace=scene.trace, picture_delivery=picture_delivery)
    return registry, card, packet


def _same_run(card, registry, rcs_text: str, *, require_context: bool = True) -> None:
    """Reject a mismatched RCS/facts pair before any fragment is protected.

    The two outputs of one Render agree on the take, the frame membership, the identities,
    the shots and the speech.  The v2.1 context header additionally states the entity,
    character, shot, fact and speech counts of that run; a disagreement means the files come
    from different renders and the compilation stops.
    """
    if getattr(card, 'structured', False):
        expected = tuple((shot.shot_id, shot.frame_indices[0], shot.frame_indices[-1])
                         for shot in sorted(registry.shots, key=lambda item: item.index))
        actual = tuple((shot.shot_id, shot.first_frame, shot.last_frame) for shot in card.shots)
        if actual != expected:
            raise DirectorError('structured context shot identities or frame ranges disagree with registry')
        return
    version = (card.version or '').lstrip('vV')
    if require_context and not version.startswith('2.'):
        raise DirectorError('protected placeholders require RESOLVED_CINEMATIC_SCENE v2.1 or '
                            f'later; received {card.version}')
    checks = (
        ('entities', len(registry.entities)),
        ('characters', len(registry.characters())),
        ('shots', len(registry.shots)),
        ('facts', len(registry.facts)),
        ('speech_events', len(registry.speech)),
    )
    counts = dict(declared_counts(rcs_text))
    if not counts:
        if require_context:
            raise DirectorError('RESOLVED_CINEMATIC_SCENE has no readable SCENE counts; the '
                                'sources cannot be proved to come from the same Render')
        return
    for key, actual in checks:
        if key in counts and counts[key] != actual:
            raise DirectorError(f'RESOLVED_CINEMATIC_SCENE and SPATIAL_FACTS_JSON disagree on the '
                                f'{key} count ({counts[key]} vs {actual}); they do not come from '
                                'the same Render')
    if counts.get('records', 0) and not card.records:
        if require_context:
            raise DirectorError('RESOLVED_CINEMATIC_SCENE declares context records but none could '
                                'be read')


def build_placeholder_packet(rcs_text: str, facts_text: str):
    """Resolve the protected placeholder packet and its request for the same two outputs."""
    registry, card, packet = _resolve_sources(rcs_text, facts_text)
    _same_run(card, registry, rcs_text)
    protected = build_protected_packet(registry, card, packet, rcs_text)
    request = build_placeholder_request(protected, rcs_text)
    return protected, request


def build_semantic_packet(rcs_text: str, facts_text: str, *, reference_transport: str | None = None):
    """Resolve the Semantic Fact Contract and its request for the same two outputs.

    The contract is built from the typed registry and the parsed RCS card only.
    A hash mismatch between the two sources stops the compilation: the archive of
    LAB-03 is exported separately, with the mismatch recorded.
    """
    from ..semantic_v2.prompt_contract import (build_contract_from_sources,
                                               semantic_packet_id)
    try:
        contract, registry, card = build_contract_from_sources(
            rcs_text, facts_text, reference_transport=reference_transport)
    except SemanticContractError as exc:
        raise DirectorError(f'semantic fact contract rejected: {exc}') from exc
    _same_run(card, registry, rcs_text, require_context=False)
    request = build_semantic_request(contract, rcs_text, semantic_packet_id(contract))
    return contract, request
