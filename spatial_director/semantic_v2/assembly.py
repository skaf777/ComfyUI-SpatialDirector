"""Protected final assembly of the six-field MiniMax H3 prompt.

Protected spatial fragments are inserted verbatim.  Authored appearance,
performance and speech are separate additions.  No JSON contract, fact id or
diagnostic text reaches the model prompt.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import re

from .manifest import Manifest, verify_manifest
from .realize import (SECTION_DEFINITIONS, SECTION_DETAIL, SECTION_MUSIC, SECTION_RETENTION,
                      SECTION_SOUND, SECTION_SUMMARY, SpatialRealization, render_template)
from .facts import FactRegistry
from .ontology import Predicate

HEADINGS = ('subject_definitions:', 'summary:', 'retention_analysis:',
            'detailed_description:', 'overall_soundscape:', 'non_diegetic_music:')
_INTERNAL = re.compile(r'spatialdirector\.|fact_id|\bschema\b|\[SPATIAL|\[RENDERED|\[SCENE JSON\]|'
                       r'\[PERIPHERAL|\{|\}|MANIFEST')


class AssemblyError(ValueError):
    """The protected assembly is incomplete or leaked an internal structure."""


@dataclass(frozen=True)
class PerformanceView:
    appearance: dict
    environment: dict | None
    dialogue: tuple
    events: tuple
    soundscape: str | None
    music: str | None
    directions: dict | None = None


def _time(value):
    value = Decimal(value)
    minutes = int(value // 60)
    return f'{minutes:02d}:{value - Decimal(minutes * 60):06.3f}'


def _join(items):
    items = list(items)
    if not items:
        return ''
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return items[0] + ' and ' + items[1]
    return ', '.join(items[:-1]) + ' and ' + items[-1]


def _sentence(text):
    text = text.strip()
    return text[0].upper() + text[1:] if text else text


def subject_fragments(realization, performance, registry):
    """Subject and environment definitions as traced, protected fragments."""
    from .manifest import Fragment
    labels = dict(realization.labels)
    identity_facts = {fact.subject_id: fact for fact in registry.facts
                      if fact.predicate == Predicate.IDENTITY}
    reference_facts = {fact.subject_id: fact for fact in registry.facts
                       if fact.predicate == Predicate.REFERENCE}
    fragments = []
    for identity, number in sorted(realization.subject_numbers, key=lambda item: item[1]):
        entity = registry.entity_map().get(identity)
        entry = performance.appearance.get(identity) or {}
        description = entry.get('description')
        if entity is None or not description:
            raise AssemblyError(f'appearance is missing for visible character {labels.get(identity)}')
        if entity.picture is None:
            raise AssemblyError(f'visible character {labels.get(identity)} has no Picture binding')
        reference = reference_facts.get(identity)
        description = description.strip()
        label = labels.get(identity, identity)
        prefix = re.match(r'^' + re.escape(label) + r'\s*[,:—-]\s*', description, re.IGNORECASE)
        if prefix:
            description = description[prefix.end():].strip()
        parameters = {'number': number, 'label': label,
                      'picture': entity.picture, 'description': description,
                      'proxy_color': reference.typed_value().proxy_color if reference else None}
        fact_ids = tuple(item for item in (
            identity_facts[identity].fact_id if identity in identity_facts else None,
            reference.fact_id if reference is not None else None) if item)
        fragments.append(Fragment(f'subject_{number:02d}', SECTION_DEFINITIONS,
                                  render_template('subject_definition_v1', parameters),
                                  fact_ids, 'subject_definition_v1', True, parameters))
    if performance.environment:
        parameters = {'number': realization.environment_subject,
                      'pictures': list(realization.environment_pictures),
                      'description': performance.environment['description']}
        fragments.append(Fragment('environment_00', SECTION_DEFINITIONS,
                                  render_template('environment_definition_v1', parameters),
                                  (), 'environment_definition_v1', False, parameters))
    return tuple(fragments)


def video_fragment(scene_type='INTERIOR'):
    from .manifest import Fragment
    parameters = {} if scene_type == 'INTERIOR' else {'scene_type': scene_type}
    text = render_template('video_reference_v1', parameters)
    return Fragment('video_reference_00', SECTION_DEFINITIONS, text, (),
                    'video_reference_v1', False, parameters)


def _summary(realization, performance, registry):
    shots = [registry.shot_map()[shot_id] for shot_id, _, _ in realization.shots]
    duration = shots[-1].end_s - shots[0].start_s if shots else Decimal('0')
    duration_text = str(int(duration)) if duration == int(duration) else str(duration)
    names = _join(dict(realization.labels).get(identity, identity)
                  for identity in realization.visible_characters)
    text = f'[reference generation] A {duration_text}-second, {len(shots)}-shot take'
    text += f' with {names}.' if names else '.'
    cuts = ', '.join(_time(shot.start_s) for shot in shots[1:])
    if cuts:
        text += f' Hard cuts fall at {cuts}.'
    if performance.dialogue:
        actor, language, _, start, end, _, _ = performance.dialogue[0]
        label = dict(realization.labels).get(actor, actor)
        text += f' {label} speaks one continuous {language} line from {_time(start)} to {_time(end)}.'
    camera = next((fact for fact in registry.facts
                   if fact.predicate == Predicate.CAMERA
                   and fact.shot_id == shots[0].shot_id), None) if shots else None
    if camera is not None and camera.typed_value().direction_world:
        text += f' It opens looking {camera.typed_value().direction_world}.'
    if performance.directions and performance.directions.get('summary'):
        summary = performance.directions['summary'].strip()
        if summary:
            text += ' ' + summary
    return text


def _retention(realization, performance, registry):
    labels = dict(realization.labels)
    lines = []
    for identity, number in sorted(realization.subject_numbers, key=lambda item: item[1]):
        shots = sorted({fact.shot_id for fact in registry.facts
                        if fact.predicate == Predicate.SCREEN_BOUNDS
                        and fact.subject_id == identity and fact.shot_id})
        order = {shot_id: index + 1 for index, (shot_id, _, _) in enumerate(realization.shots)}
        appeared = ', '.join(f'[Shot {order[shot_id]}]' for shot_id in shots if shot_id in order)
        lines.append(f'<Subject {number}> (appears in {appeared}): fully_preserved - '
                     'identity and assigned appearance.')
    refs = ', '.join(f'<Picture {item}>' for item in realization.environment_pictures)
    lines.append(f'<Subject {realization.environment_subject}> Environment: fully_preserved - '
                 f'fixed layout, assigned architecture, equipment and materials from {refs}.')
    lines.append('<Video 1> (camera and editing structure): fully_preserved - the assigned '
                 'structural role is retained.')
    return '\n'.join(lines)


def _performance_paragraphs(shot_id, performance, realization, registry, shots, voices):
    labels = dict(realization.labels)
    clauses = []
    events = [event for event in performance.events if event.get('shot_id') == shot_id]
    events.sort(key=lambda event: (Decimal(str(event['start_s'])), event.get('sequence') or 0,
                                   event['actor_id']))
    grouped: dict[tuple, list] = {}
    for event in events:
        if event.get('time_basis') == 'within_shot':
            grouped.setdefault(('within',), []).append(event)
        else:
            grouped.setdefault((Decimal(str(event['start_s'])), Decimal(str(event['end_s']))),
                               []).append(event)
    for key, group in grouped.items():
        prefix = 'Throughout the shot' if key == ('within',) else (
            f'From {_time(key[0])} to {_time(key[1])}')
        phrases = []
        for event in group:
            label = labels.get(event['actor_id'], event['actor_id'])
            action = event['action'].strip().rstrip('.')
            if event.get('target_id'):
                target = labels.get(event['target_id'], event['target_id'])
                action += f' toward {target}'
            phrases.append(f'{label} {action}')
        clauses.append(f'{prefix}, {_join(phrases)}.')
    shot = shots[shot_id]
    for actor, language, text, start, end, delivery, _quote in performance.dialogue:
        if not (shot.start_s <= start < shot.end_s or start < shot.start_s < end):
            continue
        label = labels.get(actor, actor)
        number = dict(realization.subject_numbers).get(actor)
        voice = voices.get(actor)
        identity = (f'<Subject {number}> {label}' if number else label) + (
            f' ({voice})' if voice else '')
        if start < shot.start_s < end:
            clauses.append(f'The voice of {identity} continues into this shot as the line runs '
                           f'to {_time(end)}.')
        else:
            lead = (f'At {_time(start)}, {identity} begins a continuous {language} line that ends '
                    f'at {_time(end)}:' if voice else
                    f'At {_time(start)}, {identity} speaks:')
            clauses.append(f'{lead} <d>[{language}] {text}</d>')
            if delivery:
                clauses.append(f'The delivery is {delivery}.')
    return clauses


def _style(environment):
    if not environment:
        return ''
    for sentence in re.split(r'(?<=\.)\s+', environment['description']):
        if re.search(r'\b(glow|illuminat|light the room|ceiling light|accents)\b', sentence,
                     re.IGNORECASE):
            sentence = sentence.strip()
            return sentence if sentence.endswith('.') else sentence + '.'
    return ''


def _soundscape(performance, realization):
    labels = dict(realization.labels)
    if performance.soundscape:
        text = _sentence(performance.soundscape.strip())
        return text if text.endswith('.') else text + '.'
    if not performance.dialogue:
        return 'No sound is authored for this take.'
    pieces = []
    for actor, language, _, start, end, _, _quote in performance.dialogue:
        pieces.append(f'{labels.get(actor, actor)} speaks in {language} from {_time(start)} '
                      f'to {_time(end)}')
    return (_join(pieces) + '. No other ambience, effects or non-diegetic sound are authored '
            'for this take.')


def _authored_directions(shot_id, index, performance):
    if not performance.directions:
        return ''
    for shot in performance.directions.get('shots') or ():
        if shot.get('number') == index + 1:
            text = (shot.get('direction') or '').strip()
            if performance.dialogue and text:
                text = re.sub(r'<d>.*?</d>', '', text)
                text = re.sub(r'"[^"]*"', '', text)
                text = re.sub(r'—\s*speech\s*\d{2}:\d{2}\.\d+\s*[–-]\s*\d{2}:\d{2}\.\d+', '',
                              text)
                text = re.sub(r'<Picture \d+> \([^)]+\) says in [A-Za-z]+:\s*', '', text)
                text = re.sub(r'\s+', ' ', text).strip(' ,;')
                text = re.sub(r'\s+([.,;])', r'\1', text)
                text = re.sub(r'\.\s*\.', '.', text)
            if text and not text.endswith('.'):
                text += '.'
            return text
    return ''


def assemble(realization: SpatialRealization, registry: FactRegistry, manifest: Manifest,
             performance: PerformanceView, additions_by_shot: dict | None = None,
             additions_diagnostics: tuple[str, ...] = ()) -> tuple[str, tuple[str, ...]]:
    verify_manifest(manifest, registry)
    additions_by_shot = additions_by_shot or {}
    labels = dict(realization.labels)
    shots = registry.shot_map()

    definitions_text = '\n'.join(part for part in realization.section(SECTION_DEFINITIONS) if part)
    if registry.scene_type != 'INTERIOR':
        scene_lines = (['The surface is the world plane Y=0 m.'] if registry.scene_type == 'SURFACE'
                       else ['Positions use world coordinates.'])
        for entity in registry.entities:
            if entity.kind == 'object' and entity.pitch_deg is not None and entity.present:
                scene_lines.append(f'{labels.get(entity.source_id, entity.label)}: centre '
                                   f'X {entity.x_m}, Y {entity.y_m}, Z {entity.z_m} m; '
                                   f'yaw {entity.yaw_deg}°, pitch {entity.pitch_deg}°, roll {entity.roll_deg}°.')
        definitions_text += '\n' + '\n'.join(scene_lines)

    voices = {}
    for actor, _language, _text, _start, _end, _delivery, _quote in sorted(
            performance.dialogue, key=lambda item: (item[3], item[0])):
        voices.setdefault(actor, f'S{len(voices) + 1}')

    detailed = []
    style = _style(performance.environment)
    setting = (f'{style} ' if style else '') + (
        f'The whole take stays inside <Subject {realization.environment_subject}>, with the '
        'architecture, materials and appearance of the Pictures preserved.')
    detailed.append(setting)
    for index, (shot_id, start, end) in enumerate(realization.shots):
        shot = shots[shot_id]
        continues = any(item[3] < start < item[4] for item in performance.dialogue)
        if index and continues:
            detailed.append('<scenetrans>\n<scenetrans>')
        # Select by shot: every detail fragment carries its shot through its facts.
        selected = []
        for fragment in realization.fragments:
            if fragment.section != SECTION_DETAIL:
                continue
            fact_shots = {registry.by_id()[fact_id].shot_id for fact_id in fragment.fact_ids
                          if fact_id in registry.by_id()}
            if shot_id in fact_shots:
                selected.append(fragment)
        grouped = {'camera': [], 'cast': [], 'composition': [], 'events': []}
        for fragment in selected:
            template = fragment.template_id
            if template in ('shot_intro_v1', 'camera_v1'):
                grouped['camera'].append(fragment.text)
            elif template in ('cast_v1', 'absence_v1', 'visibility_v1'):
                grouped['cast'].append(fragment.text)
            elif template in ('composition_v1', 'screen_order_v1', 'screen_overlap_v1',
                              'background_v1'):
                grouped['composition'].append(fragment.text)
            elif template.startswith('event_') or template == 'changes_v1':
                grouped['events'].append(fragment.text)
            else:
                grouped['cast'].append(fragment.text)
        paragraphs = []
        for key in ('camera', 'cast', 'composition', 'events'):
            if grouped[key]:
                paragraphs.append(' '.join(grouped[key]))
        for track in registry.object_tracks:
            identity = str(track.get('char_id') or '')
            entity = registry.entity_map().get(identity)
            if entity is None or entity.kind != 'object':
                continue
            for key in track.get('keyframes', ()):
                when = key.get('time_s')
                centre = key.get('center_m') or ()
                if when is None or not start <= Decimal(str(when)) <= end or len(centre) != 3:
                    continue
                paragraphs.append(f"At {_time(str(when))}, {labels.get(identity, entity.label)} has centre "
                                  f"X {centre[0]}, Y {centre[1]}, Z {centre[2]} m; "
                                  f"yaw {key['yaw_deg']}°, pitch {key['pitch_deg']}°, roll {key['roll_deg']}°.")
        authored = _authored_directions(shot_id, index, performance)
        if authored:
            paragraphs.append(authored)
        performance_lines = _performance_paragraphs(shot_id, performance, realization, registry,
                                                    shots, voices)
        if performance_lines:
            paragraphs.append(' '.join(performance_lines))
        extra = additions_by_shot.get(shot_id)
        if extra:
            paragraphs.append(' '.join(extra))
        detailed.extend(paragraph for paragraph in paragraphs if paragraph)
    detailed_text = '\n\n'.join(detailed)

    summary_text = _summary(realization, performance, registry)
    retention_text = _retention(realization, performance, registry)
    sound_text = _soundscape(performance, realization)
    music_text = performance.music or 'N/A'

    sections = [(HEADINGS[0], definitions_text), (HEADINGS[1], summary_text),
                (HEADINGS[2], retention_text), (HEADINGS[3], detailed_text),
                (HEADINGS[4], sound_text), (HEADINGS[5], music_text)]
    prompt = '\n\n'.join(name + '\n' + body for name, body in sections) + '\n'
    verify_manifest(manifest, registry)
    if _INTERNAL.search(prompt):
        raise AssemblyError('an internal contract marker reached the final H3 prompt')
    for heading in HEADINGS:
        if prompt.count(heading) != 1:
            raise AssemblyError(f'H3 section {heading} is missing or duplicated')
    return prompt, additions_diagnostics
