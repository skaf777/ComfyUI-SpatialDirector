"""Validate the artistic answer against the frozen director packet.

The validator is categorical, not a word blacklist: the response may not contain
H3 sections, references, dialogue, spatial relations, station changes or body
orientation changes.  Anatomical side words are allowed because
``raises her left hand`` is a gesture, not a blocking instruction.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import json
import re

from .contracts import (DirectorError, DirectorPacket, PerformanceEvent, RESPONSE_SCHEMA,
                        ValidatedPerformance, packet_id)
from .director_request import ALLOWED_KINDS, EXCLUDED_KINDS

_SPEECH_KINDS = ('articulation', 'delivery')
_SHOT_KINDS = ('lighting', 'atmosphere')
_TOP_FIELDS = {'schema', 'packet_id', 'shots', 'soundscape', 'music', 'unresolved'}
_SHOT_FIELDS = {'shot_id', 'events'}
_EVENT_REQUIRED = {'source_id', 'kind', 'start_s', 'end_s', 'text'}
_EVENT_OPTIONAL = {'actor_id', 'target_id', 'speech_event_id'}
_HEADINGS = ('subject_definitions', 'retention_analysis', 'detailed_description',
             'overall_soundscape', 'non_diegetic_music', 'summary')

_CAMERA_WORDS = re.compile(
    r'\b(?:cameras?|framing|frame|screen|shots?|close-?ups?|wide shot|zoom|pan|tilt|'
    r'cuts?|editing|edit|composition|blocking|foreground|background|midground|off-?screen)\b',
    re.I)
_MOTION = re.compile(
    r'\b(?:moves?|moved|walk(?:s|ing|ed)?|steps?|stepping|strides?|cross(?:es|ing|ed)?|'
    r'enters?|entered|leaves?|exits?|approaches?|retreats?|relocates?|repositions?|travels?|'
    r'goes|went|runs?|running|sits? down|stands? up|rises from|kneels?|lies down)\b|'
    r'\bmoving\s+(?:to|towards?|into|onto|behind|beside|across|away|out of)\b', re.I)
_BODY = re.compile(
    r'\b(?:turns?|turning|rotates?|swivels?|pivots?)\s+(?:her|his|their|the)\s+'
    r'(?:body|torso|shoulders?|stance)\b|'
    r'\b(?:body|torso|stance)\b[^.;]{0,30}\b(?:turns?|rotates?|faces?|facing|is turned)\b|'
    r'\bfaces?\s+(?:the|her|his|their)\s+\w+|\bfacing\b|\bchanges? (?:her|his|their) position\b',
    re.I)
_TURNS_SIDE = re.compile(r'\b(?:turns?|rotates?)\s+(?:to\s+)?(?:the\s+)?(?:left|right)\b', re.I)
_HEAD_OR_FACE = re.compile(r'\b(?:head|face|eyes?|gaze|chin)\b', re.I)
_RELATIONS = re.compile(
    r'\b(?:left|right)\s+(?:side|edge|end|corner)\b|'
    r'\b(?:side|edge|end|corner)\s+of\s+(?:the|a|an)\b|'
    r'\b(?:centre|center)\s+of\s+the\b|\bstations?\b|'
    r'\b(?:is|stands?|remains?|now)\s+(?:behind|in front of|beside|next to|opposite|'
    r'across from|beneath|underneath)\b', re.I)
_REFERENCES = re.compile(r'<|>|\b(?:Picture|Subject|Video)\s+\d+\b|\b(?:shot|scene)\s+\d+\b',
                         re.I)
_DIGITS = re.compile(r'\d')
_QUOTES = re.compile(r'["“”]')
_WORD = re.compile(r"[A-Za-z']+")
_NUMBER = re.compile(r'^[0-9]+(?:\.[0-9]+)?$')


class PerformanceError(DirectorError):
    """The artistic response violates the protected contract."""


def _strip_fence(text: str) -> str:
    text = text.strip().lstrip('\ufeff')
    match = re.match(r'^```(?:json)?\s*\n(?P<body>.*?)\n?```\s*$', text, re.S | re.I)
    return match.group('body') if match else text


def _decimal(value, where):
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise PerformanceError(f'{where}: time must be a decimal number or string')
    try:
        number = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise PerformanceError(f'{where}: invalid time {value!r}') from exc
    if not number.is_finite():
        raise PerformanceError(f'{where}: invalid time {value!r}')
    return number


def _text_problems(text, packet, kind, where, errors):
    if not isinstance(text, str) or not text.strip():
        errors.append(f'{where}: text is empty')
        return
    text = text.strip()
    if '\n' in text or '\r' in text:
        errors.append(f'{where}: text must be a single line')
    if len(text) > 300:
        errors.append(f'{where}: text is longer than 300 characters')
    lowered = text.casefold()
    if any(heading in lowered for heading in _HEADINGS):
        errors.append(f'{where}: text contains an H3 section heading')
    if _REFERENCES.search(text):
        errors.append(f'{where}: text introduces a Picture, Subject, Video or shot reference')
    if _QUOTES.search(text):
        errors.append(f'{where}: text must not contain quoted dialogue')
    if _CAMERA_WORDS.search(text):
        errors.append(f'{where}: text contains a camera, framing or editing instruction')
    if _DIGITS.search(text):
        errors.append(f'{where}: text must not contain numeric spatial measurements or times')
    if kind not in _SHOT_KINDS:
        if _MOTION.search(text):
            errors.append(f'{where}: text moves or re-stations the actor; movement is spatial')
        if _BODY.search(text):
            errors.append(f'{where}: text changes body orientation; that is spatial')
        elif _TURNS_SIDE.search(text) and not _HEAD_OR_FACE.search(text):
            errors.append(f'{where}: text turns the body to a side; that is spatial')
        if _RELATIONS.search(text):
            errors.append(f'{where}: text introduces a spatial relation')
    for dialogue in packet.speech:
        words = _WORD.findall(str(dialogue.text).casefold())
        if len(words) >= 3 and ' '.join(words) in ' '.join(_WORD.findall(lowered)):
            errors.append(f'{where}: text reproduces authored dialogue')
            break
    character_labels = sorted(({subject.label for subject in packet.subjects} |
                               {label for _, label, kind in packet.entities
                                if kind == 'character'}), key=len, reverse=True)
    for label in character_labels:
        if len(label) < 2:
            continue
        if re.search(r'(?<!\w)' + re.escape(label) + r'(?!\w)', text, re.I):
            errors.append(f'{where}: text uses the character name {label!r}; use actor_id or '
                          'target_id instead')


def _validate_event(packet, shot, raw, index, characters, entities_by_id, errors, events):
    where = f'{shot.shot_id} event {index + 1}'
    start_errors = len(errors)
    if not isinstance(raw, dict):
        errors.append(f'{where}: not an object')
        return
    keys = set(raw)
    unknown = keys - _EVENT_REQUIRED - _EVENT_OPTIONAL
    missing = _EVENT_REQUIRED - keys
    if unknown:
        errors.append(f'{where}: unknown fields {sorted(unknown)}')
        return
    if missing:
        errors.append(f'{where}: missing {sorted(missing)}')
        return
    kind = raw['kind']
    if not isinstance(kind, str):
        errors.append(f'{where}: kind must be a string')
        return
    if kind in EXCLUDED_KINDS:
        errors.append(f'{where}: {kind!r} is a spatial instruction, not an artistic event')
        return
    if kind not in ALLOWED_KINDS:
        errors.append(f'{where}: unsupported kind {kind!r}')
        return

    source_id = raw['source_id']
    sources = {source.source_id: source for source in packet.sources_for(shot.shot_id)}
    if source_id not in sources:
        errors.append(f'{where}: unknown source_id {source_id!r} for this shot')
        return

    actor = raw.get('actor_id')
    if actor is not None:
        if not isinstance(actor, str) or actor not in characters:
            errors.append(f'{where}: unknown actor_id {actor!r}')
            return
    elif kind not in _SHOT_KINDS and kind != 'visual_effect':
        errors.append(f'{where}: kind {kind!r} needs an actor_id')
        return

    target = raw.get('target_id')
    if target is not None:
        if not isinstance(target, str) or target not in entities_by_id:
            errors.append(f'{where}: unknown target_id {target!r}')
            return
        if kind not in ('gaze', 'head_turn', 'visual_effect'):
            errors.append(f'{where}: target_id is not supported for kind {kind!r}')
        if kind == 'gaze' and target not in characters:
            errors.append(f'{where}: a gaze target must be a character')
        if kind == 'head_turn' and target not in characters:
            errors.append(f'{where}: a head-turn target must be a character')
        if kind == 'gaze' and target == actor:
            errors.append(f'{where}: a gaze target cannot be the actor')
        if kind == 'visual_effect':
            member = (target in shot.visible_ids or target in shot.approximate_ids or
                      target in shot.object_ids or
                      target in {entity_id for entity_id, _ in shot.character_states})
            if not member:
                errors.append(f'{where}: target_id {target!r} is not in this shot')

    speech_id = raw.get('speech_event_id')
    if kind in _SPEECH_KINDS:
        if speech_id is None:
            errors.append(f'{where}: {kind} needs a speech_event_id')
            return
        speech = packet.speech_map().get(speech_id)
        if speech is None:
            errors.append(f'{where}: unknown speech_event_id {speech_id!r}')
            return
        if speech.actor_id != actor:
            errors.append(f'{where}: speech_event_id {speech_id!r} belongs to another actor')
        if not (speech.start_s < shot.end_s and speech.end_s > shot.start_s):
            errors.append(f'{where}: speech_event_id {speech_id!r} does not overlap this shot')
    elif speech_id is not None:
        errors.append(f'{where}: speech_event_id is not supported for kind {kind!r}')

    try:
        start = _decimal(raw['start_s'], where + ' start_s')
        end = _decimal(raw['end_s'], where + ' end_s')
    except PerformanceError as exc:
        errors.append(str(exc))
        return
    if start < shot.start_s or end > shot.end_s:
        errors.append(f'{where}: interval {start}–{end} s is outside {shot.shot_id} '
                      f'({shot.start_s}–{shot.end_s} s)')
        return
    if start > end:
        errors.append(f'{where}: start_s is after end_s')
        return
    _text_problems(raw['text'], packet, kind, where, errors)
    if len(errors) > start_errors:
        return
    events.append(PerformanceEvent(
        shot_id=shot.shot_id, source_id=source_id, actor_id=actor, kind=kind,
        text=raw['text'].strip(), start_s=start, end_s=end, target_id=target,
        speech_event_id=speech_id))


def _validate_text_field(packet, value, where, errors, musical=False):
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        errors.append(f'{where}: must be null or a non-empty string')
        return None
    text = value.strip()
    if len(text) > 400 or '\n' in text:
        errors.append(f'{where}: must be one short paragraph')
    if _REFERENCES.search(text) or any(heading in text.casefold() for heading in _HEADINGS):
        errors.append(f'{where}: must not contain references or H3 headings')
    if _QUOTES.search(text):
        errors.append(f'{where}: must not contain quoted dialogue')
    if not musical and _CAMERA_WORDS.search(text):
        errors.append(f'{where}: must not contain a camera or editing instruction')
    return text


def validate_performance(response: str, packet: DirectorPacket) -> ValidatedPerformance:
    """Validate the response structurally; unresolved sources block compilation."""
    if not isinstance(response, str) or not response.strip():
        raise PerformanceError('DIRECTOR_RESPONSE is empty')
    try:
        data = json.loads(_strip_fence(response))
    except (TypeError, json.JSONDecodeError) as exc:
        raise PerformanceError('DIRECTOR_RESPONSE is not valid JSON') from exc
    if not isinstance(data, dict):
        raise PerformanceError('DIRECTOR_RESPONSE must be a JSON object')

    errors: list[str] = []
    if set(data) - _TOP_FIELDS:
        errors.append(f'unknown top-level fields {sorted(set(data) - _TOP_FIELDS)}')
    if data.get('schema') != RESPONSE_SCHEMA:
        errors.append(f'unsupported performance schema {data.get("schema")!r}')
    expected_id = packet_id(packet)
    if data.get('packet_id') != expected_id:
        errors.append('packet_id does not match the supplied DIRECTOR_PACKET')

    characters = {subject.entity_id for subject in packet.subjects}
    entities_by_id = {entity_id: label for entity_id, label, _ in packet.entities}
    if not entities_by_id:
        entities_by_id = {subject.entity_id: subject.label for subject in packet.subjects}

    unresolved: list[str] = []
    raw_unresolved = data.get('unresolved')
    if not isinstance(raw_unresolved, list):
        errors.append('unresolved must be an array')
        raw_unresolved = []
    known_sources = {source.source_id for source in packet.performance_sources}
    for index, item in enumerate(raw_unresolved):
        where = f'unresolved entry {index + 1}'
        if not isinstance(item, dict) or set(item) != {'source_id', 'reason'}:
            errors.append(f'{where}: must be a source_id/reason object')
            continue
        source_id = item.get('source_id')
        if source_id not in known_sources:
            errors.append(f'{where}: unknown source_id {source_id!r}')
            continue
        reason = str(item.get('reason') or '').strip()
        if not reason:
            errors.append(f'{where}: reason is empty')
            continue
        unresolved.append(f'{source_id}: {reason}')

    soundscape = _validate_text_field(packet, data.get('soundscape'), 'soundscape', errors)
    music = _validate_text_field(packet, data.get('music'), 'music', errors, musical=True)

    raw_shots = data.get('shots')
    if not isinstance(raw_shots, list):
        raise PerformanceError('DIRECTOR_RESPONSE shots must be an array')
    shots = packet.shot_map()
    seen = {}
    events: list[PerformanceEvent] = []
    for entry in raw_shots:
        if not isinstance(entry, dict):
            errors.append('a shot entry is not an object')
            continue
        if set(entry) - _SHOT_FIELDS or not _SHOT_FIELDS <= set(entry):
            errors.append(f'shot entry fields must be exactly {sorted(_SHOT_FIELDS)}')
            continue
        shot_id = entry['shot_id']
        if shot_id not in shots:
            errors.append(f'unknown shot_id {shot_id!r}')
            continue
        if shot_id in seen:
            errors.append(f'duplicate shot_id {shot_id!r}')
            continue
        seen[shot_id] = entry
        if not isinstance(entry['events'], list):
            errors.append(f'{shot_id}: events must be an array')
            continue
        for index, raw in enumerate(entry['events']):
            _validate_event(packet, shots[shot_id], raw, index, characters, entities_by_id,
                            errors, events)
    for shot_id in shots:
        if shot_id not in seen:
            errors.append(f'missing shot {shot_id!r}')

    coverage = {source.source_id: 0 for source in packet.performance_sources}
    for event in events:
        coverage[event.source_id] = coverage.get(event.source_id, 0) + 1
    declared = {item.split(':', 1)[0] for item in unresolved}
    for source in packet.performance_sources:
        count = coverage.get(source.source_id, 0)
        if count == 0 and source.source_id not in declared:
            errors.append(f'{source.source_id}: performance source was silently dropped')
        if count and source.source_id in declared:
            errors.append(f'{source.source_id}: reported unresolved but also expressed')

    if errors:
        raise PerformanceError('DIRECTOR_RESPONSE rejected: ' + '; '.join(dict.fromkeys(errors)))

    order = {shot.shot_id: shot.shot_number for shot in packet.shots}
    events.sort(key=lambda event: (order[event.shot_id], event.start_s, event.kind,
                                   event.actor_id or '', event.source_id))
    diagnostics = (
        'Source coverage is structural: an accepted source_id proves traceability, not that '
        'every nuance of the authored sentence survived.',
    )
    return ValidatedPerformance(
        schema=RESPONSE_SCHEMA,
        packet_id=expected_id,
        events=tuple(events),
        soundscape=soundscape,
        music=music,
        unresolved=tuple(unresolved),
        diagnostics=diagnostics,
        source_coverage=tuple(sorted(coverage.items())))
