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
from .director_request import build_director_request, build_request_payload
from .performance import PerformanceError, validate_performance
from .rcs_adapter import (RcsContextRecord, ResolvedSceneCard, RcsError,
                          context_header, parse_context_records, parse_rcs)
from .spatial_writer import ProtectedScene, build_protected_scene

__all__ = [
    'DIAGNOSTICS_SCHEMA', 'HEADINGS', 'PACKET_SCHEMA', 'REQUEST_SCHEMA', 'RESPONSE_SCHEMA',
    'DirectorError', 'DirectorPacket', 'PerformanceError', 'PerformanceEvent',
    'PerformanceSource', 'ProtectedScene', 'ProtectedShot', 'RcsError', 'RcsContextRecord', 'ResolvedSceneCard',
    'SpeechBinding', 'SubjectBinding', 'ValidatedPerformance', 'assemble_h3', 'assembly_trace',
    'build_director_request', 'build_packet', 'build_protected_scene', 'build_request_payload',
    'context_header', 'parse_context_records',
    'dump_packet', 'format_seconds', 'load_packet', 'packet_id', 'parse_rcs',
    'protected_fragments', 'validate_performance', 'verify_protected',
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
    from ..semantic_v2.contract import ContractError, parse_contract
    try:
        parsed = parse_contract(facts_text)
    except ContractError as exc:
        raise DirectorError(f'SPATIAL_FACTS_JSON rejected: {exc}') from exc
    registry = parsed.registry
    if not registry.speech_complete:
        raise DirectorError('structured speech is incomplete: ' +
                            ('; '.join(registry.speech_unresolved) or 'contract marked incomplete'))
    card = parse_rcs(rcs_text, registry)
    scene = build_protected_scene(registry, card)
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
        trace=scene.trace)
    request = build_director_request(packet)
    # The request length is stable under the final digest because the digest has a
    # fixed width; record it, then rebuild both from the final packet body.
    packet = replace(packet, stats=packet.stats + (
        ('director_request_characters', len(request)),))
    return packet, build_director_request(packet)
