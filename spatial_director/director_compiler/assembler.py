"""Final protected six-field MiniMax H3 assembly.

The spatial block is inserted verbatim from the frozen packet.  Performance is
inserted from the validated response.  Dialogue is inserted from the structured
speech records.  Nothing here asks a language model for another text.
"""
from __future__ import annotations

from collections import Counter
from decimal import Decimal
import re

from .contracts import (HEADINGS, DirectorError, DirectorPacket, ValidatedPerformance,
                        format_seconds)
from .performance import _SPEECH_KINDS

_PRESENCE = {
    'H': 'partly hidden',
    'B': 'off-screen behind the camera',
    'O': 'off-screen',
    'U': 'visibility unresolved',
    'E': 'outside the frame',
    'N': 'not present',
}


def _sentence(text: str) -> str:
    text = text.strip()
    if not text:
        return text
    text = text[0].upper() + text[1:]
    return text if text[-1] in '.!?' else text + '.'


def _join(items) -> str:
    items = list(items)
    if not items:
        return ''
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return items[0] + ' and ' + items[1]
    return ', '.join(items[:-1]) + ' and ' + items[-1]


def _interval(shot) -> str:
    return f'{format_seconds(shot.start_s)}–{format_seconds(shot.end_s)} s'


# --- subject definitions -------------------------------------------------------------------------------------------


def _subject_definitions(packet: DirectorPacket) -> str:
    lines = []
    for subject in sorted(packet.subjects, key=lambda item: item.subject_number):
        line = f'<Subject {subject.subject_number}> is {subject.label}'
        if subject.picture_number is not None:
            line += f' from <Picture {subject.picture_number}>'
        line += '.'
        if subject.proxy_color:
            line += (f' The {subject.proxy_color} mannequin in <Video {packet.video_number}> '
                     'represents this character\'s structural placement and body orientation.')
        else:
            line += (f' The mannequin in <Video {packet.video_number}> represents this '
                     'character\'s structural placement and body orientation.')
        if subject.picture_number is not None:
            line += f' The actual appearance is defined by <Picture {subject.picture_number}>.'
        if subject.appearance:
            line += ' ' + _sentence(subject.appearance)
        lines.append(line)
    environment = packet.environment_text
    if environment or packet.environment_pictures:
        refs = _join(f'<Picture {item}>' for item in packet.environment_pictures)
        line = f'<Subject {packet.environment_subject_number}> Environment'
        line += f', {refs}' if refs else ''
        line += ': ' + (_sentence(environment) if environment else
                        'the environment appearance is defined by the reference Pictures.')
        lines.append(line)
    lines.append(f'<Video {packet.video_number}> is the frame-aligned structural and camera '
                 'reference.')
    return ' '.join(lines)


# --- summary ------------------------------------------------------------------------------------------------------


def _summary(packet: DirectorPacket) -> str:
    shots = packet.shots
    duration = format_seconds(packet.duration_s)
    fps = Decimal(packet.fps)
    fps_text = str(int(fps)) if fps == fps.to_integral_value() else f'{fps.normalize():f}'
    text = (f'A {duration}-second, {len(shots)}-shot take at {fps_text} fps '
            f'and {packet.aspect} aspect.')
    names = _join(subject.label for subject in packet.subjects)
    if names:
        text += f' The take features {names}.'
    cuts = [format_seconds(shot.start_s) for shot in shots[1:]]
    if cuts:
        text += ' Hard cuts fall at ' + _join(f'{item} s' for item in cuts) + '.'
    if packet.environment_text:
        first = re.split(r'(?<=[.!?])\s+', packet.environment_text.strip())[0]
        text += (' The setting is defined by the reference Pictures: ' +
                 (first[0].lower() + first[1:] if first else first))
        text += '' if text.endswith('.') else '.'
    if packet.staging_summary:
        text += ' ' + _sentence(packet.staging_summary)
    text += (f' Pictures define appearance; <Video {packet.video_number}> defines the '
             'frame-aligned camera, edit, stations and scale.')
    return text


# --- retention ----------------------------------------------------------------------------------------------------


def _retention(packet: DirectorPacket) -> str:
    pictures = sorted({subject.picture_number for subject in packet.subjects
                       if subject.picture_number is not None} |
                      set(packet.environment_pictures))
    lines = []
    if pictures:
        lines.append('The Pictures define identity, appearance, costume, materials and '
                     'environment design: ' + _join(f'<Picture {item}>' for item in pictures) +
                     '.')
    lines.append(f'<Video {packet.video_number}> defines camera, framing, editing, physical '
                 'stations, relative scale, spatial arrangement, represented movement and '
                 'structural occlusion.')
    lines.append('Each character remains visually distinct and every proxy represents exactly '
                 'one character; no proxy is merged with another.')
    lines.append('The simplified previs geometry and conditional mannequin colours are not '
                 'final costume, material or character appearance.')
    lines.append('The structural reference does not contain facial expression, articulation or '
                 'gestures; those are authored performance.')
    return ' '.join(lines)


# --- performance and speech ---------------------------------------------------------------------------------------


def _actor_label(packet, entity_id):
    for subject in packet.subjects:
        if subject.entity_id == entity_id:
            return subject.label
    for identity, label, _ in packet.entities:
        if identity == entity_id:
            return label
    return entity_id


def _clause(packet, event) -> str:
    label = _actor_label(packet, event.actor_id) if event.actor_id else ''
    text = event.text.strip().rstrip('.')
    target = _actor_label(packet, event.target_id) if event.target_id else None
    kind = event.kind
    if kind == 'emotion':
        clause = f'{label} is {text}'
    elif kind == 'expression':
        clause = f"{label}'s expression is {text}"
    elif kind in ('gaze', 'head_turn'):
        clause = f'{label} {text}' + (f' toward {target}' if target else '')
    elif kind == 'delivery':
        clause = f"{label}'s delivery is {text}"
    elif kind in ('lighting', 'atmosphere'):
        clause = f'{label}: {text}' if label else text
    elif kind == 'visual_effect':
        clause = (f'{text}, affecting {target}' if target else
                  f'{label}: {text}' if label else text)
    else:
        clause = f'{label} {text}'
    if clause.startswith('The '):
        clause = 't' + clause[1:]
    return clause


def _timed_group(packet, shot, key, events) -> str:
    if key == 'throughout':
        prefix = 'Throughout the shot, '
    elif events[0].instant:
        prefix = f'At {format_seconds(events[0].start_s)} s, '
    else:
        prefix = (f'From {format_seconds(events[0].start_s)} to '
                  f'{format_seconds(events[0].end_s)} s, ')
    clauses = list(dict.fromkeys(_clause(packet, event) for event in events))
    body = '; '.join(clauses) if len(clauses) > 3 else _join(clauses)
    return prefix + body + '.'


def _performance_lines(packet, performance, shot) -> list[str]:
    groups = {}
    for event in performance.events_for(shot.shot_id):
        if event.kind in _SPEECH_KINDS:
            continue
        if event.start_s <= shot.start_s and event.end_s >= shot.end_s:
            key = 'throughout'
        else:
            key = (event.start_s, event.end_s)
        groups.setdefault(key, []).append(event)
    order = sorted((key for key in groups if key != 'throughout'),
                   key=lambda item: (item[0], item[1]))
    if 'throughout' in groups:
        order.insert(0, 'throughout')
    return [_timed_group(packet, shot, key, groups[key]) for key in order]


def _presence(shot, actor_id) -> str:
    if actor_id in shot.visible_ids:
        return 'visible in frame'
    if actor_id in shot.approximate_ids:
        return 'approximately visible'
    state = dict(shot.character_states).get(actor_id, 'U')
    return _PRESENCE.get(state, 'visibility unresolved')


def _speech_lines(packet, performance, shot) -> list[str]:
    lines = []
    records = {event.event_id: event for event in packet.speech}
    for index, speech in enumerate(packet.speech, 1):
        if not (speech.start_s < shot.end_s and speech.end_s > shot.start_s):
            continue
        label = _actor_label(packet, speech.actor_id)
        targets = speech.addressee_ids or ((speech.addressee,) if speech.addressee else ())
        addressee = ', '.join(_actor_label(packet, target) for target in targets)
        delivered = [event for event in performance.events_for(shot.shot_id)
                     if event.speech_event_id == speech.event_id and
                     event.kind in _SPEECH_KINDS]
        delivery = [event.text.strip().rstrip('.') for event in delivered
                    if event.kind == 'delivery']
        articulation = [event.text.strip().rstrip('.') for event in delivered
                        if event.kind == 'articulation']
        if speech.start_s < shot.start_s:
            line = (f'The voice of {label} continues the {speech.language} line A{index} to '
                    f'{format_seconds(speech.end_s)} s; the spoken words are not repeated in '
                    'this shot.')
            if delivery:
                line += f' The delivery is {delivery[0]}.'
            lines.append(line)
            continue
        line = f'{label}, {_presence(shot, speech.actor_id)}, speaks'
        if addressee:
            line += f' to {addressee}'
        line += f': <d>[{speech.language}] {speech.text}</d>'
        lines.append(line)
        if articulation:
            lines.append(_sentence(f'{label} {articulation[0]}'))
        if delivery:
            lines.append(_sentence(f"The delivery is {delivery[0]}"))
    return lines


# --- detailed description -----------------------------------------------------------------------------------------


def _detailed(packet, performance) -> str:
    blocks = ['[World] ' + packet.world_text]
    for shot in packet.shots:
        block = [f'[Shot {shot.shot_number}] {_interval(shot)} '
                 f'(frames {shot.first_frame}–{shot.last_frame})']
        block.append('CAMERA: ' + shot.camera_text)
        cast = shot.cast_text.strip()
        block.append(cast if cast.upper().startswith('CAST') else 'CAST: ' + cast)
        block.append('COMPOSITION: ' + shot.composition_text)
        block.append('CHANGES: ' + shot.changes_text)
        lines = _performance_lines(packet, performance, shot)
        block.append('PERFORMANCE: ' + (' '.join(lines) if lines else
                                        'No further authored character action is recorded in '
                                        'this interval.'))
        speech = _speech_lines(packet, performance, shot)
        if speech:
            block.append('SPEECH: ' + ' '.join(speech))
        blocks.append('\n'.join(block))
    return '\n\n'.join(blocks)


# --- sound and music ----------------------------------------------------------------------------------------------


def _soundscape(packet, performance) -> str:
    parts = []
    if packet.soundscape_text:
        parts.append(_sentence(packet.soundscape_text))
    else:
        parts.append('No authored sound environment is recorded beyond the dialogue.')
    if performance.soundscape:
        parts.append(_sentence(performance.soundscape))
    for index, speech in enumerate(packet.speech, 1):
        label = _actor_label(packet, speech.actor_id)
        parts.append(f'{label} speaks one continuous {speech.language} line A{index} from '
                     f'{format_seconds(speech.start_s)} to {format_seconds(speech.end_s)} s.')
    if not packet.speech:
        parts.append('No dialogue is present in this take.')
    return ' '.join(parts)


def _music(packet, performance) -> str:
    if not packet.music_text:
        return 'N/A'
    text = _sentence(packet.music_text)
    if performance.music:
        text += ' ' + _sentence(performance.music)
    return text


# --- verification -------------------------------------------------------------------------------------------------


def protected_fragments(packet: DirectorPacket) -> dict[str, str]:
    fragments = {'world': packet.world_text}
    for shot in packet.shots:
        fragments[f'{shot.shot_id}:camera'] = shot.camera_text
        fragments[f'{shot.shot_id}:cast'] = shot.cast_text
        fragments[f'{shot.shot_id}:composition'] = shot.composition_text
        fragments[f'{shot.shot_id}:changes'] = shot.changes_text
    return fragments


def verify_protected(packet: DirectorPacket, prompt: str,
                     performance: ValidatedPerformance | None = None) -> tuple[str, ...]:
    """Byte-for-byte check that no protected fragment was rewritten or dropped."""
    failures = []
    for name, text in protected_fragments(packet).items():
        if text and text not in prompt:
            failures.append(f'{name}: protected fragment is missing or was modified')
    expected = Counter(text for text in protected_fragments(packet).values() if text)
    for text, count in expected.items():
        if prompt.count(text) < count:
            failures.append('a protected fragment appears fewer times than supplied')
            break
    for heading in HEADINGS:
        pattern = re.compile(rf'(?m)^{re.escape(heading)}:$')
        if len(pattern.findall(prompt)) != 1:
            failures.append(f'{heading}: must appear exactly once as a top-level field')
    for record in packet.speech:
        tag = f'<d>[{record.language}] {record.text}</d>'
        if prompt.count(tag) != 1:
            failures.append(f'{record.event_id}: dialogue must be written exactly once')
    return tuple(dict.fromkeys(failures))


def assembly_trace(packet: DirectorPacket, performance: ValidatedPerformance) -> list[dict]:
    rows = [{'fragment': 'world', 'source': 'rcs:WORLD', 'shot_id': None, 'fact_ids': []}]
    for source, shot_id, fact_ids in packet.trace:
        rows.append({'fragment': source, 'source': shot_id, 'shot_id': None,
                     'fact_ids': list(fact_ids)})
    for shot in packet.shots:
        rows.append({'fragment': f'shot:{shot.shot_id}:camera',
                     'source': f'rcs:SHOT {shot.shot_number:02d} CAMERA',
                     'shot_id': shot.shot_id, 'fact_ids': []})
        rows.append({'fragment': f'shot:{shot.shot_id}:performance',
                     'source': 'director_response', 'shot_id': shot.shot_id, 'fact_ids': []})
    for record in packet.speech:
        rows.append({'fragment': 'speech', 'source': f'structured_speech:{record.event_id}',
                     'shot_id': None, 'fact_ids': []})
    return rows


def assemble_h3(packet: DirectorPacket, performance: ValidatedPerformance) -> str:
    """Assemble the six H3 fields in the exact required order."""
    if not performance.complete:
        detail = '; '.join(performance.unresolved) or 'a performance source was not expressed'
        raise DirectorError('performance is incomplete: ' + detail)
    sections = (
        ('subject_definitions', _subject_definitions(packet)),
        ('summary', _summary(packet)),
        ('retention_analysis', _retention(packet)),
        ('detailed_description', _detailed(packet, performance)),
        ('overall_soundscape', _soundscape(packet, performance)),
        ('non_diegetic_music', _music(packet, performance)),
    )
    prompt = '\n\n'.join(f'{name}:\n{body}' for name, body in sections)
    failures = verify_protected(packet, prompt, performance)
    if failures:
        raise DirectorError('final assembly failed its protected check: ' + '; '.join(failures))
    return prompt
