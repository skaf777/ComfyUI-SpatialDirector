"""Build the artistic request sent to the existing DeepSeek node.

The request never carries the full RCS, the fact registry or the protected
spatial prompt.  It carries the identities, the resolved shot intervals, the
visibility classification, the authored performance sources and a short spatial
reference for context.

The request is JSON only.  The performance SKILL is not concatenated here: it is
supplied separately through the DeepSeek prompt node.
"""
from __future__ import annotations

import json

from .contracts import DirectorPacket, REQUEST_SCHEMA, RESPONSE_SCHEMA, format_seconds, packet_id

ALLOWED_KINDS = (
    'emotion', 'expression', 'gesture', 'head_turn', 'gaze', 'eye_movement', 'articulation',
    'delivery', 'lighting', 'atmosphere', 'visual_effect',
)
EXCLUDED_KINDS = (
    'camera', 'blocking', 'body_orientation', 'character_position', 'object_position',
    'shot_boundary', 'dialogue',
)
_PRESENCE = {
    'V': 'visible in frame', 'P': 'visible reference plane', 'E': 'peripheral view',
    'H': 'occluded', 'B': 'behind the camera', 'O': 'outside the frame',
    'U': 'visibility unresolved', 'N': 'not present',
}


def _speech_for_shot(packet, shot):
    overlap = []
    for event in packet.speech:
        if event.start_s < shot.end_s and event.end_s > shot.start_s:
            item = {
                'event_id': event.event_id,
                'actor_id': event.actor_id,
                'start_s': format_seconds(event.start_s),
                'end_s': format_seconds(event.end_s),
                'language': event.language,
                'text': event.text,
                'addressee_id': event.addressee,
            }
            if event.addressee_ids:
                item['addressee_ids'] = list(event.addressee_ids)
            overlap.append(item)
    return overlap


def _objects(packet, shot):
    labels = {entity_id: (label, kind) for entity_id, label, kind in packet.entities}
    objects = []
    for entity_id in shot.object_ids:
        label, kind = labels.get(entity_id, (entity_id, 'object'))
        if kind == 'wall':
            # Wall regions are stated as resolved architecture, not effect targets.
            continue
        objects.append({'entity_id': entity_id, 'name': label, 'kind': kind})
    return objects


def build_request_payload(packet: DirectorPacket) -> dict:
    characters = {subject.entity_id for subject in packet.subjects}
    # Keep the fixed entity set per shot so an effect can target an existing object.
    shots = []
    for shot in packet.shots:
        states = [{'entity_id': entity_id, 'status': _PRESENCE.get(state, state)}
                  for entity_id, state in shot.character_states]
        shots.append({
            'shot_id': shot.shot_id,
            'shot_number': shot.shot_number,
            'start_s': format_seconds(shot.start_s),
            'end_s': format_seconds(shot.end_s),
            'frames': [shot.first_frame, shot.last_frame],
            'visible_characters': [item for item in shot.visible_ids if item in characters],
            'approximate_characters': [item for item in shot.approximate_ids if item in characters],
            'character_states': states,
            'staging': [{'entity_id': entity_id, 'position': text}
                        for entity_id, text in shot.positions],
            'objects': _objects(packet, shot),
            'performance_sources': [
                {'source_id': source.source_id, 'text': source.text,
                 'at_s': None if source.at_s is None else format_seconds(source.at_s),
                 **({'end_s': format_seconds(source.end_s)} if source.end_s is not None else {})}
                for source in packet.sources_for(shot.shot_id)],
            'speech_events': _speech_for_shot(packet, shot),
        })
    payload = {
        'schema': REQUEST_SCHEMA,
        'packet_id': packet_id(packet),
        'take': {
            'duration_s': format_seconds(packet.duration_s),
            'fps': format_seconds(packet.fps),
            'aspect': packet.aspect,
            'shot_count': len(packet.shots),
            'music': packet.music_text or None,
        },
        'subjects': [
            {'entity_id': subject.entity_id, 'name': subject.label,
             'picture': subject.picture_number, 'appearance': subject.appearance}
            for subject in packet.subjects],
        'shots': shots,
        'response_schema': {
            'schema': RESPONSE_SCHEMA,
            'packet_id': packet_id(packet),
            'top_level_fields': ['schema', 'packet_id', 'shots', 'soundscape', 'music',
                                 'unresolved'],
            'shot_fields': ['shot_id', 'events'],
            'event_fields_required': ['source_id', 'kind', 'start_s', 'end_s', 'text'],
            'event_fields_optional': ['actor_id', 'target_id', 'speech_event_id'],
            'allowed_kinds': list(ALLOWED_KINDS),
            'excluded_kinds': list(EXCLUDED_KINDS),
            'unresolved_entry_fields': ['source_id', 'reason'],
        },
    }
    conflicts = [item for item in packet.diagnostics if item.startswith('SOURCE_CONFLICT ')]
    if conflicts:
        payload['source_conflicts'] = conflicts
    return payload


def build_director_request(packet: DirectorPacket) -> str:
    """The request JSON, ready for the existing DeepSeek node.

    No SKILL text and no prose wrapper: the request is exactly one JSON object.
    """
    payload = build_request_payload(packet)
    return json.dumps(payload, ensure_ascii=False, indent=2)


# --- protected placeholder mode -----------------------------------------------------------------------------------

_PLACEHOLDER_PURPOSE = {
    'WORLD:LAYOUT': 'world layout: architecture, room orientation, wall segments, openings and '
                    'fixed equipment',
    'WORLD:STAGING': 'start-of-take character stations, physical placement and body orientation',
}
_SHOT_PURPOSE = {
    'CAMERA': 'shot timing, camera placement, viewing direction, movement, angle and spatial '
              'anchor',
    'CAST': 'visible cast identity, Subject/Picture binding, screen position, body orientation, '
            'view angle, established occlusion and crop',
    'COMPOSITION': 'key spatial relations, equipment placement, perspective, architectural '
                   'background and visibility in this shot',
}


def placeholder_purposes(token: str) -> str:
    body = token.strip('{}').split(':', 1)[-1]
    if body in _PLACEHOLDER_PURPOSE:
        return _PLACEHOLDER_PURPOSE[body]
    if body.startswith('SHOT_'):
        return _SHOT_PURPOSE.get(body.rsplit(':', 1)[-1], 'resolved shot data')
    if body.startswith('SPEECH:'):
        return ('the exact dialogue line, speaker, reference identity, language, addressee and '
                'start and end time')
    return 'resolved protected data'


def build_placeholder_request(packet, rcs_text: str) -> str:
    """The request for the placeholder mode. It carries the RCS once, not inside the list."""
    from .placeholders import (PLACEHOLDER_DRAFT_SCHEMA, PLACEHOLDER_REQUEST_SCHEMA,
                               placeholder_packet_id)
    identifier = placeholder_packet_id(packet)
    shots = []
    for shot in packet.shots:
        shots.append({
            'shot_id': shot.shot_id,
            'shot_number': shot.shot_number,
            'start_s': format_seconds(shot.start_s),
            'end_s': format_seconds(shot.end_s),
            'frames': [shot.first_frame, shot.last_frame],
            'tokens': list(packet.shot_tokens(shot.shot_id)),
        })
    placeholders = []
    for token in packet.world_tokens():
        placeholders.append({'token': token, 'scope': 'world', 'required': True,
                             'purpose': placeholder_purposes(token)})
    for shot in packet.shots:
        for token in packet.shot_tokens(shot.shot_id):
            placeholders.append({'token': token, 'scope': shot.shot_id, 'required': True,
                                 'purpose': placeholder_purposes(token)})
    speech = []
    for index, record in enumerate(packet.speech, 1):
        token = f'{{{{SD:SPEECH:A{index}}}}}'
        speech.append({
            'token': token,
            'event_id': record.event_id,
            'start_shot': packet.speech_start_shot(token),
            'scope': packet.speech_start_shot(token),
            'required': True,
            'purpose': placeholder_purposes(token),
        })
        placeholders.append({'token': token, 'scope': packet.speech_start_shot(token),
                             'required': True, 'purpose': placeholder_purposes(token)})
    payload = {
        'schema': PLACEHOLDER_REQUEST_SCHEMA,
        'packet_id': identifier,
        'take': {
            'duration_s': format_seconds(packet.duration_s),
            'fps': format_seconds(packet.fps),
            'aspect': packet.aspect,
            'title': packet.title,
            'shot_count': len(packet.shots),
        },
        'subjects': [
            {'entity_id': subject.entity_id, 'name': subject.label,
             'subject': f'<Subject {subject.subject_number}>',
             'picture': (None if subject.picture_number is None
                         else f'<Picture {subject.picture_number}>')}
            for subject in packet.subjects],
        'shots': shots,
        'placeholders': placeholders,
        'speech': speech,
        'rcs': rcs_text,
        'response_schema': {
            'schema': PLACEHOLDER_DRAFT_SCHEMA,
            'packet_id': identifier,
            'top_level_fields': ['schema', 'packet_id', 'summary', 'retention_analysis', 'world',
                                 'shots', 'overall_soundscape', 'non_diegetic_music'],
            'shot_fields': ['shot_id', 'body'],
        },
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


# --- semantic fact contract mode -----------------------------------------------------------------------------------


def build_semantic_request(contract, rcs_text: str, packet_id_text: str) -> str:
    """The source-data request for the semantic contract mode.

    The complete RCS appears exactly once, followed by the compact contract and
    the technical identifiers of the same Render.  The request carries no
    language-model instruction, no writing rule and no compiler/auditor text:
    those live only in the external SKILLs.  The same data is sent to the
    existing DeepSeek Compiler and to the existing DeepSeek Auditor.
    """
    from ..semantic_v2.prompt_contract import CONTRACT_SCHEMA

    from .delivery_guard import request_view
    import hashlib
    spec = json.loads(contract.delivery_spec_json) if contract.delivery_spec_json else None
    view = request_view(rcs_text, spec['transport']) if spec else rcs_text
    contract_text = _contract_text(contract)
    stats = dict(contract.stats)
    speech = _speech_assembly(spec, contract)
    payload = {
        'schema': 'spatialdirector.semantic_contract_request/1',
        'context_id': contract.context_id,
        'packet_id': packet_id_text,
        'contract_sha256': contract.contract_sha256,
        'source_status': contract.source_status,
        'take': {
            'title': contract.title,
            'duration_s': format_seconds(contract.duration_s),
            'fps': format_seconds(contract.fps),
            'aspect': contract.aspect,
            'source_facts': stats.get('source_facts'),
            'obligations': stats.get('obligations_total'),
        },
        'context': {
            'context_id': contract.context_id,
            'resolved_cinematic_scene': view,
            **({'reference_transport': spec['transport'],
                'h3_delivery_contract': spec,
                'rcs_view_provenance': {'source_sha256': contract.rcs_sha256,
                                        'view_sha256': hashlib.sha256(view.encode('utf-8')).hexdigest(),
                                        'is_derived_view': view != rcs_text}} if spec else {}),
            'semantic_fact_contract': contract_text,
            'semantic_fact_contract_form': 'COMPACT',
            'full_contract_schema': CONTRACT_SCHEMA,
            'full_contract_sha256': contract.contract_sha256,
            'registry_sha256': contract.registry_sha256,
            **({'speech_assembly': speech} if speech else {}),
            'counts': [list(item) for item in contract.stats],
            'limitations': list(contract.limitations),
            'conflicts': [list(item) for item in contract.conflicts],
        },
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _speech_assembly(spec, contract):
    """The derived deterministic speech plan, or ``None`` for a legacy contract.

    The plan is built from the protected typed events and the resolved identity
    registry.  A value returned by the language model is never read back.
    """
    if not spec:
        return None
    from .final_validation import context_from_contract
    from .speech_assembly import build_speech_plan, speech_command_payload
    from .speech_ir import is_typed_speech_spec
    if not is_typed_speech_spec(spec):
        return None
    context = context_from_contract(contract)
    if not context.deterministic_speech:
        return None
    return speech_command_payload(build_speech_plan(context))


def _contract_text(contract) -> str:
    """The compact presentation sent to the compiler and the auditor."""
    from ..semantic_v2.compact_contract import serialize_contract_compact
    return serialize_contract_compact(contract)
