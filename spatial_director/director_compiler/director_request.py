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
            overlap.append({
                'event_id': event.event_id,
                'actor_id': event.actor_id,
                'start_s': format_seconds(event.start_s),
                'end_s': format_seconds(event.end_s),
                'language': event.language,
                'text': event.text,
                'addressee_id': event.addressee,
            })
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
                 'at_s': None if source.at_s is None else format_seconds(source.at_s)}
                for source in packet.sources_for(shot.shot_id)],
            'speech_events': _speech_for_shot(packet, shot),
        })
    payload = {
        'schema': REQUEST_SCHEMA,
        'packet_id': packet_id(packet),
        'task': ('Extract the authored performance of this take into structured artistic events. '
                 'Do not restate or correct the resolved spatial structure.'),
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
        'output_contract': {
            'schema': RESPONSE_SCHEMA,
            'packet_id': packet_id(packet),
            'top_level_fields': ['schema', 'packet_id', 'shots', 'soundscape', 'music',
                                 'unresolved'],
            'shot_fields': ['shot_id', 'events'],
            'event_fields_required': ['source_id', 'kind', 'start_s', 'end_s', 'text'],
            'event_fields_optional': ['actor_id', 'target_id', 'speech_event_id'],
            'allowed_kinds': list(ALLOWED_KINDS),
            'excluded_kinds': list(EXCLUDED_KINDS),
            'time_format': 'decimal seconds as strings; an instant event may use equal start_s '
                           'and end_s',
            'identity_rule': ('Use only the supplied entity_id values. Do not create, rename or '
                              'renumber characters, Pictures, Subjects or Videos.'),
            'source_rule': ('Every performance source must be represented by at least one event '
                            'or reported in "unresolved" with its source_id.'),
            'unresolved_entry': {'source_id': 'performance_NN_NN', 'reason': 'short reason'},
            'example_event': {
                'source_id': 'performance_02_01',
                'actor_id': 'niza',
                'kind': 'head_turn',
                'target_id': 'irma',
                'start_s': '3.300',
                'end_s': '3.300',
                'text': 'lifts her head and turns it',
            },
        },
    }
    return payload


def build_director_request(packet: DirectorPacket) -> str:
    """The request JSON, ready for the existing DeepSeek node.

    No SKILL text and no prose wrapper: the request is exactly one JSON object.
    """
    payload = build_request_payload(packet)
    return json.dumps(payload, ensure_ascii=False, indent=2)
