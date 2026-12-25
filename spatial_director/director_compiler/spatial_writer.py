"""Programmatic protected spatial writing.

Every statement in this module is either copied from the resolved RCS section or
formatted from an already resolved typed fact.  Nothing is re-projected,
re-measured or re-decided here.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import re

from .contracts import (DirectorError, PerformanceSource, ProtectedShot, SpeechBinding,
                        SubjectBinding, format_seconds)
from .rcs_adapter import (ResolvedSceneCard, character_states, shot_bounds,
                          visible_entities)
from ..semantic_v2.ontology import Predicate
from ..text_numbers import metres

_SENTENCE = re.compile(r'(?<=[.!?])\s+')
_LEADING_AT = re.compile(r'^At\s+(?P<time>[0-9]+(?:\.[0-9]+)?)\s*s\s*,\s*', re.I)
_AUTHORED_SOURCE = re.compile(r'^Authored performance source\s*\([^)]*\)\s*:\s*', re.I)
_AUTHORED = re.compile(r'^Authored performance\s*\([^)]*\)\s*:\s*', re.I)
_FRAMING = re.compile(r'\bFraming goal\s*:[^.;]*(?:;\s*|\.\s*|$)', re.I)
_CONTRACT_SENTENCE = re.compile(
    r'^(?:Speech event\s+\w+|No timed authored performance supplied|Only .* lips move\.?$|'
    r'No other spoken line\.?$|Authored performance[^:]*:?$)', re.I)
_SPEECH_SOURCE = re.compile(r'\bsays\s+in\s+[^:]{0,80}:\s*["\u201c]|\bSpeech interval\s+\d', re.I)
_NONE_AUTHORED = re.compile(r'^(?:none|no non-diegetic music|not specified|n/?a)', re.I)
_ENV_META = re.compile(r'^Authored appearance only;[^.]*\.\s*', re.I)


@dataclass(frozen=True)
class ProtectedScene:
    subjects: tuple[SubjectBinding, ...]
    environment_subject_number: int
    environment_pictures: tuple[int, ...]
    environment_text: str
    world_text: str
    staging_summary: str
    shots: tuple[ProtectedShot, ...]
    speech: tuple[SpeechBinding, ...]
    performance_sources: tuple[PerformanceSource, ...]
    soundscape_text: str
    music_text: str
    video_number: int
    entities: tuple[tuple[str, str, str], ...]
    diagnostics: tuple[str, ...]
    trace: tuple[tuple[str, str, tuple[str, ...]], ...]
    stats: tuple[tuple[str, int], ...]


def _label(registry, entity_id):
    entity = registry.entity_map().get(entity_id)
    return entity.label if entity is not None else entity_id


def _characters(registry):
    return tuple(registry.characters())


def _facts(registry, predicate):
    return registry.of(predicate)


def _subject_bindings(registry, card):
    entities = {entity.label.casefold(): entity for entity in _characters(registry)}
    references = {fact.subject_id: fact for fact in _facts(registry, Predicate.REFERENCE)}
    bindings = []
    for identity in card.identities:
        entity = entities.get(identity.label.casefold())
        if entity is None:
            raise DirectorError(f'RCS identity {identity.label!r} has no contract entity')
        reference = references.get(entity.source_id)
        bindings.append(SubjectBinding(
            entity_id=entity.source_id,
            label=entity.label,
            subject_number=identity.subject_number,
            picture_number=identity.picture_number,
            proxy_color=reference.typed_value().proxy_color if reference else None,
            appearance=identity.description))
    return tuple(bindings)


def _environment_binding(registry, card):
    used = {identity.subject_number for identity in card.identities}
    pictures = (tuple(card.environment_pictures) if getattr(card, 'structured', False) else
                tuple(sorted({int(item) for item in re.findall(r'<Picture\s+(\d+)>',
                                                                 card.environment_text)})))
    if card.environment is not None:
        if card.environment.subject_number in used:
            raise DirectorError('RCS environment subject number is reused by a character')
        return card.environment.subject_number, pictures
    number = next(number for number in range(1, len(used) + 2) if number not in used)
    return number, pictures


def _station_facts(registry):
    stations = {}
    for fact in _facts(registry, Predicate.RELATIVE_POSITION):
        if fact.typed_value().relation != 'station':
            continue
        if fact.subject_id in stations:
            raise DirectorError(f'{fact.subject_id}: more than one resolved station fact')
        stations[fact.subject_id] = fact
    return stations


def _orientation_facts(registry):
    return {fact.subject_id: fact for fact in _facts(registry, Predicate.ORIENTATION)}


def _distance_facts(registry):
    result = {}
    for fact in _facts(registry, Predicate.DISTANCE):
        if fact.typed_value().target == 'long_edge':
            result[fact.subject_id] = fact
    return result


def _character_sentence(registry, entity, station, orientation, distance):
    value = station.typed_value()
    parent = _label(registry, value.parent_id)
    side = value.side_world or value.local_side or 'adjacent'
    sentence = f'{entity.label} stands at the {value.end} end of the {side} side of {parent}'
    measurements = []
    if value.distance_to_end_m is not None:
        measurements.append(f'{metres(value.distance_to_end_m)} from that end')
    if distance is not None:
        measurements.append(f'{metres(distance.typed_value().distance_m)} back from the edge')
    if measurements:
        sentence += ' (' + ', '.join(measurements) + ')'
    sentence += '.'
    if orientation is None:
        return sentence + ' Body direction is not stated in the resolved contract.'
    direction = orientation.typed_value()
    facing = direction.facing_id
    body = f'Torso faces {direction.body_direction or "as resolved"}'
    if facing and facing in {item.source_id for item in _characters(registry)}:
        body += f' toward {_label(registry, facing)}'
        if direction.separated:
            body += f', across {parent}'
    elif direction.relation == 'worktop':
        body += f', across {parent}'
    return sentence + ' ' + body + '.'


def _mutual_sentences(registry, stations):
    characters = {entity.source_id: entity for entity in _characters(registry)}
    orientations = _orientation_facts(registry)
    groups = {}
    for identity, station in stations.items():
        value = station.typed_value()
        groups.setdefault((value.parent_id, value.side_world), []).append(identity)
    sentences = []
    for (parent_id, side), members in groups.items():
        if len(members) < 2:
            continue
        labels = [characters[item].label for item in members if item in characters]
        if len(labels) < 2:
            continue
        nouns = ', '.join(labels[:-1]) + ' and ' + labels[-1]
        sentences.append(f'{nouns} share the {side} side of {_label(registry, parent_id)}.')
    seen = set()
    for first in sorted(stations):
        for second in sorted(stations):
            if first >= second or (first, second) in seen:
                continue
            a, b = orientations.get(first), orientations.get(second)
            if a is None or b is None:
                continue
            if a.typed_value().facing_id != second or b.typed_value().facing_id != first:
                continue
            seen.add((first, second))
            parent = _label(registry, stations[first].typed_value().parent_id)
            same_parent = (stations[first].typed_value().parent_id ==
                           stations[second].typed_value().parent_id)
            if same_parent and a.typed_value().relation == 'along' and \
                    b.typed_value().relation == 'along':
                sentences.append(f'{characters[first].label} and {characters[second].label} '
                                 f'face each other along the shared side of {parent}.')
            elif a.typed_value().separated and b.typed_value().separated:
                sentences.append(f'{characters[first].label} and {characters[second].label} '
                                 f'face each other across {parent}.')
    return sentences


def _staging(registry, card):
    """Compact take-start staging from resolved station and body facts."""
    characters = _characters(registry)
    if not characters:
        return 'No characters are present in this take.', 'The take contains no characters.', ()
    stations = _station_facts(registry)
    missing = [entity.label for entity in characters if entity.source_id not in stations]
    if missing:
        diagnostics = (f'Contract staging is incomplete for {", ".join(missing)}; the RCS '
                       'STAGING section is preserved verbatim.',)
        return card.staging_text, '', diagnostics
    orientations = _orientation_facts(registry)
    distances = _distance_facts(registry)
    sentences = [_character_sentence(registry, entity, stations[entity.source_id],
                                     orientations.get(entity.source_id),
                                     distances.get(entity.source_id))
                 for entity in characters]
    sentences.extend(_mutual_sentences(registry, stations))
    moving = _facts(registry, Predicate.CHARACTER_MOVE)
    if moving:
        sentences.append('Stations change during the take; each change is stated in the '
                         'resolved shot where it happens.')
    else:
        sentences.append('No character changes station during the take.')
    sentences.append('Torso orientation is independent of head turns and gaze.')
    summary = (f'All {len(characters)} characters occupy resolved stations; ' +
               ('no character changes station during the take' if not moving else
                'station changes are resolved inside the shots') + '.')
    fact_ids = tuple(fact.fact_id for fact in stations.values()) + \
        tuple(fact.fact_id for fact in orientations.values()) + \
        tuple(fact.fact_id for fact in distances.values())
    return ' '.join(sentences), summary, fact_ids


def _split_sources(text):
    """Split authored performance into stable, traceable source sentences."""
    sources = []
    cleaned = _FRAMING.sub(' ', text or '')
    cleaned = _SENTENCE.split(re.sub(r'\s+', ' ', cleaned).strip())
    for sentence in cleaned:
        sentence = sentence.strip()
        if not sentence or _CONTRACT_SENTENCE.match(sentence) or _SPEECH_SOURCE.search(sentence):
            continue
        sentence = _AUTHORED_SOURCE.sub('', sentence)
        sentence = _AUTHORED.sub('', sentence)
        at_s = None
        match = _LEADING_AT.match(sentence)
        if match:
            at_s = Decimal(match.group('time'))
            sentence = sentence[match.end():]
        sentence = sentence.strip(' ;')
        if not sentence:
            continue
        sources.append((sentence, at_s))
    return sources


def _performance_sources(card):
    sources = []
    for shot in card.shots:
        for index, (text, at_s) in enumerate(_split_sources(shot.performance), 1):
            sources.append(PerformanceSource(
                shot_id=shot.shot_id,
                source_id=f'performance_{shot.number:02d}_{index:02d}',
                text=text, at_s=at_s))
    return tuple(sources)


def _speech_bindings(registry, card):
    records = {record.event_id: record for record in registry.speech}
    labels = {entity.source_id: entity for entity in _characters(registry)}
    by_label = {entity.label.casefold(): entity for entity in labels.values()}
    if len(card.speech) != len(records):
        raise DirectorError('RCS speech events and the structured contract disagree')
    bindings = []
    for parsed, record in zip(card.speech, tuple(registry.speech)):
        addressee = record.addressee_ids[0] if len(record.addressee_ids) == 1 else None
        if not record.addressee_ids and parsed.addressee:
            entity = by_label.get(parsed.addressee.casefold())
            addressee = entity.source_id if entity else None
            if entity is None:
                raise DirectorError(f'A{parsed.number}: unknown speech addressee '
                                    f'{parsed.addressee!r}')
        if record.event_id not in records:
            raise DirectorError(f'A{parsed.number}: speech event is missing from the contract')
        bindings.append(SpeechBinding(
            event_id=record.event_id, actor_id=record.actor_id, picture=int(record.picture),
            language=str(record.language), text=str(record.text),
            start_s=Decimal(record.start_s), end_s=Decimal(record.end_s), addressee=addressee,
            addressee_ids=record.addressee_ids))
    return tuple(bindings)


def _shot_character_states(registry, shot_id):
    states = character_states(registry, shot_id)
    return states


_STATE_WORDS = {
    'H': 'occluded',
    'B': 'behind the camera',
    'O': 'outside the frame',
    'U': 'visibility unresolved',
    'E': 'peripheral view',
    'N': 'not present',
}


def _shot_positions(registry, shot_id, states):
    """One compact spatial line per character, from resolved facts only."""
    confirmed, approximate, _ = visible_entities(registry, shot_id)
    facts = registry.in_shot(shot_id)
    bounds = {fact.subject_id: fact for fact in facts
              if fact.predicate == Predicate.SCREEN_BOUNDS}
    depths = {fact.subject_id: fact for fact in facts if fact.predicate == Predicate.DEPTH}
    views = {fact.subject_id: fact for fact in facts if fact.predicate == Predicate.CAMERA_VIEW}
    positions = []
    for entity in _characters(registry):
        state = states.get(entity.source_id, 'N')
        if state != 'V':
            positions.append((entity.source_id, _STATE_WORDS.get(state, 'visibility unresolved')))
            continue
        parts = []
        bound = bounds.get(entity.source_id)
        if bound is not None:
            parts.append('screen-' + bound.typed_value().region_horizontal)
        depth = depths.get(entity.source_id)
        if depth is not None:
            parts.append(depth.typed_value().band)
        view = views.get(entity.source_id)
        if view is not None and view.typed_value().body_screen_direction:
            parts.append('body ' + view.typed_value().body_screen_direction)
        text = ', '.join(part for part in parts if part) or 'in frame'
        if entity.source_id in approximate:
            text = 'approximately visible, ' + text
        positions.append((entity.source_id, text))
    return tuple(positions)


def _shot_trace(registry, shot):
    fact_ids = tuple(fact.fact_id for fact in registry.in_shot(shot.shot_id)
                     if fact.predicate in (Predicate.VISIBILITY, Predicate.SCREEN_BOUNDS,
                                           Predicate.CAMERA_VIEW, Predicate.DEPTH,
                                           Predicate.OCCLUSION, Predicate.CROP))
    return (
        (f'shot:{shot.shot_id}:camera', f'rcs:SHOT {shot.number:02d} CAMERA', ()),
        (f'shot:{shot.shot_id}:cast', f'facts:visibility+screen_bounds+camera_view+depth', fact_ids),
        (f'shot:{shot.shot_id}:composition', f'rcs:SHOT {shot.number:02d} COMPOSITION', ()),
        (f'shot:{shot.shot_id}:changes', f'rcs:SHOT {shot.number:02d} CHANGES', ()),
    )


def build_protected_scene(registry, card: ResolvedSceneCard) -> ProtectedScene:
    """Freeze the spatial part of the take before any language model is called."""
    if getattr(card, 'structured', False):
        return _build_structured_scene(registry, card)
    diagnostics = []
    subjects = _subject_bindings(registry, card)
    environment_number, environment_pictures = _environment_binding(registry, card)
    staging, summary, staging_facts = _staging(registry, card)

    world_parts = []
    if card.architecture_text:
        world_parts.append(card.architecture_text.strip())
    for title, text in card.anchor_fields:
        if not text or text.strip().lower() == 'not established.':
            continue
        world_parts.append(f'{title}: {text.strip()}')
    world_parts.append('STAGING: ' + staging.strip())
    world_text = ' '.join(part for part in world_parts if part)

    shots = []
    intervals = {shot_id: (start, end) for shot_id, start, end in shot_bounds(card, registry)}
    for parsed in card.shots:
        start, end = intervals[parsed.shot_id]
        confirmed, approximate, objects = visible_entities(registry, parsed.shot_id)
        states = _shot_character_states(registry, parsed.shot_id)
        shots.append(ProtectedShot(
            shot_id=parsed.shot_id, shot_number=parsed.number,
            start_s=start, end_s=end,
            first_frame=parsed.first_frame, last_frame=parsed.last_frame,
            camera_text=parsed.camera.strip(),
            cast_text=(parsed.cast_header.strip() + ' ' +
                       ' '.join(entry.text for entry in parsed.cast) +
                       ((' ' + parsed.cast_note) if parsed.cast_note else '')).strip(),
            composition_text=parsed.composition.strip(),
            changes_text=parsed.changes.strip(),
            visible_ids=confirmed, approximate_ids=approximate,
            character_states=states, object_ids=objects,
            positions=_shot_positions(registry, parsed.shot_id, dict(states)),
            trace=_shot_trace(registry, parsed)))
        moving = [fact for fact in registry.in_shot(parsed.shot_id)
                  if fact.predicate == Predicate.CHARACTER_MOVE]
        no_change = parsed.changes.lower().startswith('no camera or resolved character')
        if moving and no_change:
            diagnostics.append(f'{parsed.shot_id}: resolved character motion exists but the RCS '
                               'CHANGES section records no change.')
    if not shots:
        raise DirectorError('the take has no shots')

    speech = _speech_bindings(registry, card)
    sources = _performance_sources(card)
    soundscape = card.soundscape.strip()
    music = '' if not card.music or _NONE_AUTHORED.match(card.music.strip()) else card.music.strip()
    video_number = card.video_number or 1
    if card.video_number is None:
        diagnostics.append('RCS has no Video reference line; <Video 1> is assigned as the '
                           'structural reference.')

    trace = [
        ('world:architecture', 'rcs:ARCHITECTURE', ()),
        ('world:staging', 'facts:station+orientation+distance', tuple(staging_facts)),
    ]
    trace.extend((f'world:anchor:{title.lower().replace(" ", "_")}', f'rcs:{title}', ())
                 for title, _ in card.anchor_fields)
    for shot in shots:
        trace.extend(shot.trace)
    trace_rows = tuple(trace)

    if not speech and not registry.speech_complete:
        raise DirectorError('structured speech is incomplete: ' +
                            ('; '.join(registry.speech_unresolved) or 'contract marked incomplete'))

    return ProtectedScene(
        subjects=subjects,
        environment_subject_number=environment_number,
        environment_pictures=environment_pictures,
        environment_text=_ENV_META.sub('', card.environment_text).strip(),
        world_text=world_text,
        staging_summary=summary,
        shots=tuple(shots),
        speech=speech,
        performance_sources=sources,
        soundscape_text=soundscape,
        music_text=music,
        video_number=video_number,
        entities=tuple((entity.source_id, entity.label, entity.kind)
                       for entity in registry.entities),
        diagnostics=tuple(diagnostics),
        trace=trace_rows,
        stats=(
            ('world_characters', len(world_text)),
        ))


def _build_structured_scene(registry, card):
    """Realize the existing semantic obligations without reading the RCS text."""
    from ..semantic_v2.prompt_contract import build_prompt_contract, validate_prompt_contract
    from .delivery_guard import _environment_bindings, _placeholder_references

    semantic = build_prompt_contract(registry, card)
    failures = validate_prompt_contract(semantic, registry, card)
    if failures:
        raise DirectorError('structured scene validation failed: ' + '; '.join(failures))
    if semantic.unmapped:
        raise DirectorError('structured scene has required facts without obligations: ' +
                            ', '.join(f'{name}={count}' for name, count in semantic.unmapped))
    obligations = semantic.obligations

    def statements(categories, shot_id=None):
        return ' '.join(item.requirement for item in obligations
                        if item.shot_id == shot_id and item.category in categories)

    subjects = _subject_bindings(registry, card)
    environment_number, environment_pictures = _environment_binding(registry, card)
    staging = statements({'STAGING'}) or 'No character staging is resolved for this take.'
    world = statements({'WORLD_STRUCTURE', 'SPATIAL_RELATION'})
    world_text = (world + ' STAGING: ' + staging).strip()
    owners = [{'entity_id': entity.source_id, 'label': entity.label, 'kind': entity.kind,
               'picture': entity.picture, 'description': entity.description}
              for entity in registry.entities if entity.kind == 'placeholder' and entity.picture is not None]
    references = tuple(_placeholder_references({'transport': {}, 'reference_owners': owners}))
    if references:
        world_text += ' ' + ' '.join(references)
    intervals = {shot_id: (start, end) for shot_id, start, end in shot_bounds(card, registry)}
    shots = []
    for shot in card.shots:
        start, end = intervals[shot.shot_id]
        confirmed, approximate, objects = visible_entities(registry, shot.shot_id)
        states = _shot_character_states(registry, shot.shot_id)
        shots.append(ProtectedShot(
            shot_id=shot.shot_id, shot_number=shot.number, start_s=start, end_s=end,
            first_frame=shot.first_frame, last_frame=shot.last_frame,
            camera_text=statements({'CAMERA'}, shot.shot_id),
            cast_text=(statements({'IDENTITY', 'VISIBILITY'}, shot.shot_id) or
                       ('Character visibility is unresolved.' if subjects else 'No characters are present.')),
            composition_text=((statements({'SCREEN_COMPOSITION', 'OCCLUSION', 'SPATIAL_RELATION'}, shot.shot_id)
                               or 'No composition detail is resolved for this shot.') +
                              ''.join(' ' + item['sentence'] for item in
                                      _environment_bindings(registry, shot.shot_id))),
            changes_text=(statements({'TEMPORAL_CHANGE'}, shot.shot_id) or
                          'No resolved camera or character-composition change was recorded.'),
            visible_ids=confirmed, approximate_ids=approximate, character_states=states,
            object_ids=objects, positions=_shot_positions(registry, shot.shot_id, dict(states)),
            trace=tuple((f'shot:{shot.shot_id}:{item.obligation_id}', 'structured:facts',
                         tuple(item.fact_ids)) for item in obligations if item.shot_id == shot.shot_id)))
    if not shots:
        raise DirectorError('the take has no shots')
    speech = tuple(SpeechBinding(
        event_id=item.event_id, actor_id=item.actor_id, picture=item.picture,
        language=item.language, text=item.text, start_s=item.start_s, end_s=item.end_s,
        addressee=item.addressee_ids[0] if len(item.addressee_ids) == 1 else None,
        addressee_ids=item.addressee_ids) for item in registry.speech)
    sources = []
    for shot in card.shots:
        entries = []
        for when, text in card.context['performance'].get('events', ()):
            instant = Decimal(str(when))
            if shot.displayed_start <= instant < shot.displayed_end:
                entries.append((text, instant, None))
        for record in card.records:
            if record.shot_id != shot.shot_id or record.kind != 'PERFORMANCE_EVENT':
                continue
            data = record.data or {}
            if data.get('author_text'):
                direction = next((item for item in card.context['performance'].get('directions', ())
                                  if item.get('text') == data['author_text']
                                  and item.get('shot') == shot.number), {})
                timed = data.get('timed', direction.get('timed', False))
                start = data.get('start_s', direction.get('start'))
                end = data.get('end_s', direction.get('end'))
                entries.append((data['author_text'], Decimal(str(start)) if timed and start is not None else None,
                                Decimal(str(end)) if timed and end is not None and end != start else None))
            entries.extend((gesture, Decimal('0'), None) for gesture in data.get('gestures', ()))
        for index, (text, at_s, end_s) in enumerate(dict.fromkeys(entries), 1):
            sources.append(PerformanceSource(shot.shot_id,
                           f'performance_{shot.number:02d}_{index:02d}', text, at_s, end_s))
    performance = card.context['performance']
    return ProtectedScene(
        subjects=subjects, environment_subject_number=environment_number,
        environment_pictures=environment_pictures, environment_text=card.environment_text,
        world_text=world_text, staging_summary=staging, shots=tuple(shots), speech=speech,
        performance_sources=tuple(sources), soundscape_text=' '.join(
            item for item in performance.get('sound', ())
            if not re.search(r'\b(?:music|score)\b', item, re.I)),
        music_text=' '.join(item for item in performance.get('sound', ())
                            if re.search(r'\b(?:music|score)\b', item, re.I)),
        video_number=card.video_number or 1,
        entities=tuple((item.source_id, item.label, item.kind) for item in registry.entities),
        diagnostics=tuple(semantic.limitations) + tuple(
            f'SOURCE_CONFLICT {record_id} ({shot_id}): {message}'
            for record_id, shot_id, message in semantic.conflicts),
        trace=tuple(row for shot in shots for row in shot.trace),
        stats=(('world_characters', len(world_text)),))

