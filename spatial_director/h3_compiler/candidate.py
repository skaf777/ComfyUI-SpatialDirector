"""Experimental group-based six-field draft.

This is separate from the fail-closed compiler.  The prose is assembled from
composition groups (camera setup, station row, anchor equipment, background),
not from one sentence per spatial fact.  Geometry is read from the resolved V4
package and the analyzer; the writer never re-measures or re-directs a shot.
"""
import argparse
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path
from .assemble import _coverage, _labels, _spatial_hash, compile_h3
from .ir import CompileError
from .parse_v4 import parse_v4
from .performance import validate_candidate_performance
from .plan import plan_composition, plan_spatial
from .realize import (Clause, Context, compose_shot, compose_staging, compose_world,
                      realize_spatial)


def _time(value):
    value = Decimal(value)
    minutes = int(value // 60)
    return f'{minutes:02d}:{value - Decimal(minutes * 60):06.3f}'


def _sentence(text):
    text = text.strip()
    if not text:
        return text
    return text[0].upper() + text[1:]


def _capital(text):
    return text[:1].upper() + text[1:] if text else text


def _join(items):
    items = list(items)
    if not items:
        return ''
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return items[0] + ' and ' + items[1]
    return ', '.join(items[:-1]) + ' and ' + items[-1]


def _paragraph(clauses, anchor=None, alias='workstation'):
    text = ' '.join(clause.text for clause in clauses)
    if anchor:
        needle = 'the ' + _lower_first(anchor)
        position = text.lower().find(needle)
        if position != -1:
            end = position + len(needle)
            tail = text[end:].replace(needle, 'the ' + alias)
            tail = tail.replace(needle[0].upper() + needle[1:], 'The ' + alias)
            text = text[:end] + tail
    return text


def _lower_first(text):
    return text[:1].lower() + text[1:] if text else text


def _picture_bindings(facts):
    """Picture numbers and proxy colours declared in REFERENCE BINDINGS."""
    pictures = {entity.source_id: entity.picture for entity in facts.entities
                if entity.picture is not None}
    colors = {}
    bindings = dict(facts.source_sections).get('REFERENCE BINDINGS', ())
    for _, line in bindings:
        match = re.fullmatch(r'(.+?):\s*Picture (\d+);\s*([^.]+?) mannequin\.', line)
        if match:
            entity = next((item for item in facts.entities if item.name == match[1]), None)
            if entity is not None:
                pictures[entity.source_id] = int(match[2])
                colors[int(match[2])] = match[3]
            continue
        match = re.fullmatch(r'(.+?):\s*Picture (\d+)\.', line)
        if match:
            entity = next((item for item in facts.entities if item.name == match[1]), None)
            if entity is not None:
                pictures[entity.source_id] = int(match[2])
    return pictures, colors


def _visible_entities(facts):
    identities = {fact.subjects[0] for fact in facts.facts if fact.relation == 'CHARACTER_BOUNDS'}
    return [entity for entity in sorted(facts.entities,
                                        key=lambda item: (item.picture is None,
                                                          item.picture or 0, item.source_id))
            if entity.source_id in identities]


def _subject_line(entity, number, appearance, color):
    description = appearance['description'].strip().rstrip('.')
    proxy = f' {color[0].upper()}{color[1:]} mannequin in <Video 1>.' if color else ''
    return (f'<Subject {number}> {entity.name}, <Picture {entity.picture}>: '
            f'{description}.{proxy}')


def _environment_line(facts, data, number, pictures):
    description = data.environment['description'].strip()
    description = _sentence(description)
    description = re.sub(r'(?<=\. )([a-z])', lambda match: match[1].upper(), description)
    if not description.endswith('.'):
        description += '.'
    refs = ', '.join(f'<Picture {item}>' for item in pictures)
    return f'<Subject {number}> Environment, {refs}: {description}'


def _video_line(scene_type='INTERIOR'):
    if scene_type != 'INTERIOR':
        return ('<Video 1> is the reference for camera, edit, framing, projected subject positions, '
                'orientations and relative scale. Use the assigned Pictures for appearance.')
    return ('<Video 1> is the reference for the camera, edit, framing, projected placement, '
            'represented body orientations and relative scale. Reproduce its successive '
            'compositions with the real character and room appearance from the corresponding '
            'Pictures. Replace the coloured mannequins with their assigned characters at the same '
            'projected positions. The Pictures provide appearance rather than alternate camera '
            'viewpoints. Perform the authored gestures, expressions and speech naturally in this '
            'layout.')


def _summary(facts, composition, context, dialogue, composition_events):
    duration = facts.shots[-1].end_s - facts.shots[0].start_s
    duration_text = (str(int(duration)) if duration == int(duration) else str(duration))
    names = ', '.join(context.labels.get(entity.source_id, entity.name)
                      for entity in _visible_entities(facts))
    if not names and facts.scene_type != 'INTERIOR':
        object_ids = {f.subjects[0] for f in facts.facts if f.relation == 'OBJECT_SCREEN_BOUNDS'}
        names = ', '.join(context.labels.get(e.source_id, e.name) for e in facts.entities
                          if e.source_id in object_ids and e.kind == 'object')
    shots = len(facts.shots)
    text = (f'[reference generation] A {duration_text}-second, {shots}-shot take with {names}.'
            if names else f'[reference generation] A {duration_text}-second, {shots}-shot take.')
    cuts = ', '.join(_time(shot.start_s) for shot in facts.shots[1:])
    if cuts:
        text += f' Hard cuts fall at {cuts}.'
    if dialogue:
        speaker, language, _, start, end = dialogue[0]
        label = context.labels.get(speaker, speaker)
        text += f' {label} speaks one continuous {language} line from {_time(start)} to {_time(end)}.'
        gazes = [event for event in composition_events if event.get('kind') == 'gaze'
                 and event.get('target_id') and event.get('target_id') != speaker
                 and Decimal(event['start_s']) >= end]
        if gazes:
            last = max(gazes, key=lambda event: Decimal(event['start_s']))
            target = context.labels.get(last['target_id'])
            if target:
                text += f" After speaking, {label}'s gaze turns to {target}."
    first = composition.shots[0]
    if first.camera.direction:
        opposite = first.camera.direction
        swapped = '-'.join({'north': 'south', 'south': 'north', 'east': 'west',
                            'west': 'east'}.get(part, part) for part in opposite.split('-'))
        text += f' It opens on a view from the {swapped}.'
    return text


def _retention(facts, context, subjects, environment_subject, environment_pictures):
    lines = []
    for entity in _visible_entities(facts):
        shots = [str(index + 1) for index, shot in enumerate(facts.shots)
                 if any(fact.relation == 'CHARACTER_BOUNDS' and fact.shot_id == shot.id
                        and fact.subjects == (entity.source_id,) for fact in facts.facts)]
        lines.append(f'<Subject {subjects[entity.source_id]}> '
                     f'(appears in {", ".join("[Shot " + shot + "]" for shot in shots)}): '
                     f'fully_preserved - identity and assigned appearance.')
    refs = ', '.join(f'<Picture {item}>' for item in environment_pictures)
    lines.append(f'<Subject {environment_subject}> Environment: fully_preserved - fixed layout, '
                 f'assigned architecture, equipment and materials from {refs}.')
    lines.append('<Video 1> (camera and editing structure): fully_preserved - the assigned '
                 'structural role is retained.')
    return '\n'.join(lines)


def _poss_pronoun(pronoun):
    return {'she': 'her', 'he': 'his', 'they': 'their'}.get(pronoun, 'their')


def _subject_pronoun(pronoun):
    return {'she': 'she', 'he': 'he', 'they': 'they'}.get(pronoun, 'they')


def _plural_action(action):
    match = re.match(r'^(looks|keeps|rests|stays|holds|turns|lifts|draws|places|folds|meets|'
                     r'pulls|glances|nods|opens)\b', action)
    if not match:
        return None
    verb = match[1]
    return verb[:-1] + action[len(verb):]


def _event_phrase(event, label, pronoun):
    action = event['action'].strip().rstrip('.')
    kind = event['kind']
    if kind == 'expression' and not action.lower().startswith(('her ', 'his ', 'their ')):
        return f"{label}'s expression is {action}"
    if action.startswith('gaze '):
        return f"{label}'s {action}"
    if action.startswith('eyes '):
        rest = action[len('eyes '):]
        if rest.split(' ', 1)[0] in ('move', 'turn', 'lift', 'lower', 'remain', 'stay'):
            return f"{label}'s eyes {rest}"
        return f"{label}'s eyes are {rest}"
    if action.startswith('hands '):
        rest = action[len('hands '):]
        if rest.split(' ', 1)[0] in ('off', 'at', 'on', 'free', 'still'):
            return f"{label}'s hands are {rest}"
        return f"{label}'s hands {rest}"
    if action.startswith('hand '):
        return f"{label}'s {action}"
    match = re.match(r'one hand (rests|stays|remains) (on|at) (the .+)', action)
    if match:
        return f'{label} {match[1]} one hand {match[2]} {match[3]}'
    if action.startswith('one hand '):
        return f'{label} keeps one hand {action[len("one hand "):]}'
    if action == 'silent breathing':
        return f'{label} breathes silently'
    if action.startswith('hand now '):
        return f"{label}'s hand is now {action[len('hand now '):]}"
    if action.startswith('gloved hands '):
        return f"{label}'s gloved hands stay {action[len('gloved hands '):]}"
    return f'{label} {action}'


def _interval_phrases(events, labels, pronouns):
    head_turns = {}
    rest = []
    for event in events:
        action = event['action'].strip().rstrip('.')
        match = re.match(r'turns (her|his|their) head toward (.+)', action)
        if match:
            head_turns.setdefault(event['actor_id'], []).append(match[2])
        else:
            rest.append(event)
    phrases = []
    for actor, targets in head_turns.items():
        label = labels.get(actor, actor)
        phrases.append(f'{label} turns {_poss_pronoun(pronouns.get(actor, "they"))} head toward '
                       f'{_join_words(targets)}')
    grouped = {}
    for event in rest:
        grouped.setdefault((event['kind'], event['action']), []).append(event)
    for (kind, action), members in grouped.items():
        names = [labels.get(event['actor_id'], event['actor_id']) for event in members]
        if len(members) == 1:
            actor = members[0]['actor_id']
            phrases.append(_event_phrase(members[0], names[0],
                                         pronouns.get(actor, 'they')))
            continue
        plural = _plural_action(action)
        hand = re.match(r'one hand (rests|stays|remains) (on|at) (the .+)', action)
        if hand and not re.search(r'\b(her|his|their|she|he)\b', action):
            verb = hand[1][:-1] if hand[1] != 'stays' else 'stay'
            if len(names) == 2:
                phrases.append(f'{names[0]} and {names[1]} {verb} one hand '
                               f'{hand[2]} {hand[3]}')
            else:
                phrases.append(f'all four {verb} one hand {hand[2]} {hand[3]}')
        elif plural and not re.search(r'\b(her|his|their|she|he)\b', action):
            subject = ('all four' if len(names) == 4 else
                       f'{names[0]} and {names[1]}' if len(names) == 2 else ', '.join(names))
            phrases.append(f'{subject} {plural}')
        else:
            for event, name in zip(members, names):
                phrases.append(_event_phrase(event, name, pronouns.get(event['actor_id'], 'they')))
    return phrases


def _join_words(items):
    items = list(items)
    if len(items) <= 1:
        return ''.join(items)
    return ', '.join(items[:-1]) + ' and ' + items[-1]


def _head_visible(view):
    if view is None:
        return False
    parts = ' '.join(view.visible_parts + view.boundary_parts).lower()
    return 'head' in parts


def _articulation(shot, actor, pronouns):
    # The previs models no head turn: the resolved body view is the only
    # orientation evidence.  When that view is unresolved, do not replace it
    # with a guess; state only that the line is spoken on camera.
    view = next((item for item in shot.characters if item.entity_id == actor), None)
    if view is None:
        return 'The voice is heard from off-screen.'
    pronoun = pronouns.get(actor, 'they')
    head = _head_visible(view)
    side = view.side
    angle = (view.angle or '').lower()
    if side == 'rear' or angle in ('rear', 'rear three-quarter'):
        return (f'{_capital(_poss_pronoun(pronoun))} face is turned from the camera; the line is '
                f'heard on camera without visible lip movement.')
    if head and side in ('front', 'anatomical left', 'anatomical right'):
        return (f'{_capital(_poss_pronoun(pronoun))} face and lips are visible, articulating the '
                f'words.')
    if head:
        return ('The line is spoken on camera, but this view does not resolve the face or lip '
                'movement.')
    return 'The face is not visible in this view; the line is heard on camera.'


def _static_gaze(event):
    return (event['kind'] == 'gaze' and event['time_basis'] == 'within_shot'
            and re.match(r'(looks|keeps .*gaze|gaze)', event['action'].strip().lower()) is not None)


def _gaze_summary(shot, events, labels):
    summary = {}
    for event in events:
        if event['shot_id'] != shot.shot_id or not _static_gaze(event):
            continue
        if event['target_id']:
            summary.setdefault(event['actor_id'], []).append(event['target_id'])
    return {actor: tuple(sorted(set(values))) for actor, values in summary.items()}


def _performance_clauses(shot, performance, subjects, labels, pronouns, voice, deliveries):
    exact = {}
    within = []
    for event in performance.events:
        if event['shot_id'] != shot.shot_id or _static_gaze(event):
            continue
        if event['time_basis'] == 'within_shot':
            within.append(event)
        else:
            key = (Decimal(event['start_s']), Decimal(event['end_s']))
            exact.setdefault(key, []).append(event)
    clauses = []
    intervals = sorted(exact.items(), key=lambda item: item[0])
    if within:
        intervals.append((None, within))
    for key, events in intervals:
        if key is None:
            prefix = 'Throughout the shot'
        else:
            prefix = f'From {_time(key[0])} to {_time(key[1])}'
        phrases = _interval_phrases(events, labels, pronouns)
        if phrases:
            clauses.append(Clause(f'{prefix}, ' +
                                  (', '.join(phrases[:-1]) + ' and ' if len(phrases) > 1 else '') +
                                  phrases[-1] + '.', (), 'performance'))
    for actor, language, text, start, end in performance.dialogue:
        if not (shot.start_s <= start < shot.end_s or start < shot.start_s < end):
            continue
        label = labels.get(actor, actor)
        number = subjects.get(actor)
        ident = voice.get(actor)
        if start < shot.start_s < end:
            clauses.append(Clause(
                f'The voice of <Subject {number}> {label} ({ident}) continues into this shot as the '
                f'line runs to {_time(end)}.', (), 'dialogue'))
        else:
            lead = (f'At {_time(start)}, <Subject {number}> {label} ({ident}) begins a continuous '
                    f'{language} line that ends at {_time(end)}:' if ident else
                    f'At {_time(start)}, <Subject {number}> {label} speaks:')
            clauses.append(Clause(f'{lead} <d>[{language}] {text}</d>', (), 'dialogue'))
            delivery = deliveries.get((actor, start))
            if delivery:
                clauses.append(Clause(f'The delivery is {delivery}.', (), 'dialogue'))
        clauses.append(Clause(_articulation(shot, actor, pronouns), (), 'dialogue'))
    return tuple(clauses)


def _style_sentence(performance):
    if not performance.environment:
        return ''
    for sentence in re.split(r'(?<=\.)\s+', performance.environment['description']):
        if re.search(r'\b(glow|illuminat|light the room|ceiling light|accents)\b', sentence,
                     re.IGNORECASE):
            sentence = sentence.strip()
            return sentence if sentence.endswith('.') else sentence + '.'
    return ''


def _soundscape(performance, labels, deliveries):
    if performance.soundscape:
        text = _sentence(performance.soundscape.strip())
        return text if text.endswith('.') else text + '.'
    pieces = []
    for actor, language, text, start, end in performance.dialogue:
        label = labels.get(actor, actor)
        piece = f'{label} speaks in {language} from {_time(start)} to {_time(end)}'
        delivery = deliveries.get((actor, start))
        if delivery:
            piece += f'; the delivery is {delivery}'
        pieces.append(piece)
    if not pieces:
        return 'No sound is authored for this take.'
    return (_join(pieces) + '. No other ambience, effects or non-diegetic sound are authored '
            'for this take.')


def _performance_extra(performance):
    return tuple(Clause(f'Unverified performance note: {item}.', (), 'performance')
                 for item in performance.manual_review)


def candidate(semantic_text, performance_json):
    facts = parse_v4(semantic_text)
    data = validate_candidate_performance(performance_json, facts)
    labels = _labels(facts, performance_json)
    pictures, colors = _picture_bindings(facts)
    visible = _visible_entities(facts)
    if any(entity.picture is None for entity in visible):
        raise CompileError('visible subject lacks a picture')
    subjects = {entity.source_id: index + 1 for index, entity in enumerate(visible)}
    environment_subject = len(visible) + 1
    environment_head = facts.source_author_text.split('<Picture 1>:', 1)[0]
    environment_pictures = {int(item) for item in re.findall(r'<Picture (\d+)>', environment_head)}
    for first, last in re.findall(r'<Picture (\d+)>\s*(?:to|through|–|-)\s*<Picture (\d+)>',
                                  environment_head):
        environment_pictures.update(range(int(first), int(last) + 1))
    environment_pictures = sorted(environment_pictures)
    if not environment_pictures and facts.scene_type == 'INTERIOR':
        raise CompileError('environment picture is not declared')
    pronouns = {item['entity_id']: item['pronoun'] for item in data.appearances}
    appearances = {item['entity_id']: item for item in data.appearances}
    context = Context(labels, pictures, subjects, colors, pronouns, facts.scene_type)

    for entity in visible:
        if entity.source_id not in appearances:
            raise CompileError(f'appearance missing for {entity.name}')

    composition = plan_composition(facts)
    blocks = realize_spatial(plan_spatial(facts), labels, pictures)
    if _spatial_hash(blocks) != blocks.spatial_sha256:
        raise CompileError('spatial block hash mismatch')

    character_lines = []
    for entity in visible:
        color = colors.get(entity.picture)
        character_lines.append(_subject_line(entity, subjects[entity.source_id],
                                             appearances[entity.source_id], color))
    definitions = '\n' + '\n'.join(character_lines)
    definitions += '\n\n' + _environment_line(facts, data, environment_subject, environment_pictures)
    definitions += '\n\n' + _paragraph(compose_world(composition, context))
    definitions += '\n\n' + _paragraph(compose_staging(composition, context))
    definitions += '\n\n' + _video_line(facts.scene_type)

    summary = _summary(facts, composition, context, data.dialogue, data.events)
    retention = _retention(facts, context, subjects, environment_subject, environment_pictures)

    voice = {}
    for actor, language, text, start, end in sorted(data.dialogue, key=lambda item: (item[3], item[0])):
        if actor not in subjects:
            raise CompileError('offscreen-only speaker has no established H3 syntax')
        voice.setdefault(actor, f'S{len(voice) + 1}')
    raw = json.loads(performance_json)
    deliveries = {(item['actor_id'], Decimal(item['start_s'])): item.get('delivery', '')
                  for item in raw['dialogue']}

    detailed = []
    dialogue = data.dialogue
    for index, shot in enumerate(composition.shots):
        continues = any(start < shot.start_s < end for _, _, _, start, end in dialogue)
        if index and continues:
            detailed.append('<scenetrans>\n<scenetrans>')
        prose = compose_shot(shot, composition, context, index,
                             _gaze_summary(shot, data.events, labels))
        anchor_label = context.labels.get(composition.scene.anchor_id)
        paragraphs = [_paragraph(prose.camera), _paragraph(prose.cast, anchor_label),
                      _paragraph(prose.environment, anchor_label)]
        performance = _performance_clauses(shot, data, subjects, labels, pronouns, voice,
                                           deliveries)
        if performance:
            paragraphs.append(_paragraph(performance))
        detailed.extend(paragraph for paragraph in paragraphs if paragraph)
    style = _style_sentence(data)
    setting = (f'{style} ' if style else '') + (
        f'The whole take stays inside <Subject {environment_subject}>, with the lighting and '
        f'materials of the Pictures unchanged.')
    detailed.insert(0, setting)
    detailed = '\n\n'.join(detailed)

    sections = (('subject_definitions', definitions), ('summary', summary),
                ('retention_analysis', retention), ('detailed_description', detailed),
                ('overall_soundscape', _soundscape(data, labels, deliveries)),
                ('non_diegetic_music', data.music or 'N/A'))
    prompt = '\n\n'.join(name + ':\n' + body for name, body in sections) + '\n'
    if _spatial_hash(blocks) != blocks.spatial_sha256:
        raise CompileError('spatial blocks changed during candidate assembly')

    clauses = [clause for clause in compose_world(composition, context)]
    clauses += list(compose_staging(composition, context))
    anchor_label = context.labels.get(composition.scene.anchor_id)
    for index, shot in enumerate(composition.shots):
        prose = compose_shot(shot, composition, context, index,
                             _gaze_summary(shot, data.events, labels))
        clauses.append(Clause(_paragraph(prose.camera), (), 'camera'))
        clauses.append(Clause(_paragraph(prose.cast, anchor_label),
                              tuple(item for clause in prose.cast for item in clause.fact_ids),
                              'staging'))
        clauses.append(Clause(_paragraph(prose.environment, anchor_label),
                              tuple(item for clause in prose.environment for item in clause.fact_ids),
                              'environment'))
        clauses += list(_performance_clauses(shot, data, subjects, labels, pronouns, voice,
                                             deliveries))

    baseline = compile_h3(semantic_text, performance_json)
    trace = dict(baseline.fact_trace)
    used = []
    for shot in composition.shots:
        if shot.camera.line:
            used.append({'line': shot.camera.line, 'kind': 'camera', 'shot': shot.shot_id})
        if shot.axis is not None:
            used.append({'line': shot.axis.line, 'kind': 'projected_axis', 'shot': shot.shot_id})
        for move in shot.camera.moves:
            number = int(move.fact_id[1:]) if move.fact_id.startswith('L') else None
            if number is not None:
                used.append({'line': number, 'kind': 'camera_movement', 'shot': shot.shot_id})
        if shot.opening is not None:
            used.append({'line': shot.opening.line, 'kind': 'reference_plane', 'shot': shot.shot_id})
        for change in shot.scale_changes:
            used.append({'line': change.line, 'kind': 'scale_change', 'shot': shot.shot_id})
        for note in shot.offscreen:
            used.append({'line': note.line, 'kind': 'offscreen', 'shot': shot.shot_id})
    author_lines = dict(facts.source_sections).get('APPEARANCE AND PERFORMANCE', ())

    def quote_lines(quote):
        return [number for number, line in author_lines if quote in line]
    trace.update({
        'candidate_status': 'EXPERIMENTAL_NOT_ACCEPTED',
        'validator_status': baseline.status,
        'candidate_sha256': hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
        'spatial_sha256': blocks.spatial_sha256,
        'clauses': [{'scope': clause.scope, 'text': clause.text, 'fact_ids': clause.fact_ids}
                    for clause in clauses if clause.text],
        'additional_source_lines': used,
        'performance_events': [dict(event, evidence_lines=quote_lines(event['source_quote']),
                                    evidence='source_quote found; actor, action and target '
                                             'semantics not independently verified')
                               for event in data.events],
        'performance_review': list(data.manual_review),
        'appearance_evidence': [{'entity_id': item['entity_id'],
                                 'source_quote': item['source_quote'],
                                 'evidence_lines': quote_lines(item['source_quote'])}
                                for item in data.appearances],
        'environment_evidence': ([{'source_quote': quote,
                                   'evidence_lines': quote_lines(quote)}
                                  for quote in ([data.environment['source_quote']] +
                                                data.environment.get('additional_source_quotes', []))]
                                 if data.environment else []),
        'dialogue_evidence': [{'source_quote': item['source_quote'],
                               'evidence_lines': quote_lines(item['source_quote'])}
                              for item in raw['dialogue']],
        'dialogue': [{'actor_id': actor, 'language': language, 'text': text,
                      'start_s': str(start), 'end_s': str(end)}
                     for actor, language, text, start, end in data.dialogue],
        'composition': {'subjects': subjects, 'environment_subject': environment_subject,
                        'shots': [{'shot_id': shot.shot_id, 'start_s': str(shot.start_s),
                                   'end_s': str(shot.end_s), 'characters': len(shot.characters),
                                   'objects': len(shot.objects)} for shot in composition.shots]},
        'secondary_measurements': {
            'instrument_links': [{'first': first, 'second': second, 'centre_distance_m': str(gap)}
                                 for first, second, gap in composition.scene.links],
            'instrument_placements': [{'entity_id': identity, 'along_percent': str(along),
                                       'lateral': lateral}
                                      for identity, along, lateral in composition.scene.instruments],
            'camera_axis': [{'shot_id': shot.shot_id,
                             'relation': shot.camera.axis_relation,
                             'angle_deg': shot.camera.axis_angle,
                             'correction_m': (str(shot.camera.correction_m)
                                              if shot.camera.correction_m is not None else None)}
                            for shot in composition.shots],
            'wall_relations': [{'first': relation.first, 'second': relation.second,
                                'parallel': relation.parallel,
                                'perpendicular': relation.perpendicular,
                                'gap_m': (str(relation.gap_m)
                                          if relation.gap_m is not None else None)}
                               for relation in composition.scene.wall_relations],
            'scene_measurements': {
                'station_details': [{'entity_id': identity, 'end': end,
                                     'end_distance_m': str(distance),
                                     'edge_distance_m': str(edge)}
                                    for identity, end, distance, edge
                                    in composition.scene.station_details],
                'wall_distance': [{'entity_id': identity, 'wall_id': wall,
                                   'direction': direction, 'distance_m': str(distance)}
                                  for identity, wall, direction, distance
                                  in composition.scene.wall_distance],
                'nearest_characters': [{'first': first, 'second': second,
                                        'distance_m': str(distance)}
                                       for first, second, distance in composition.scene.nearest],
                'row_gaps': [{'entities': list(identities), 'gap_m': str(distance)}
                             for identities, distance in composition.scene.row_gaps],
                'wall_children': [{'wall_id': wall, 'children': list(children)}
                                  for wall, children in composition.scene.wall_children],
            },
            'shot_object_bounds': [
                {'shot_id': shot.shot_id, 'entity_id': view.entity_id,
                 'kind': 'raster' if view.raster else 'proxy',
                 'horizontal_percent': [str(view.x0), str(view.x1)],
                 'vertical_percent': [str(view.y0), str(view.y1)],
                 'camera_depth_m': (str(view.depth_from)
                                    if view.depth_from is not None else None),
                 'visible_area_percent': (str(view.visible_area)
                                          if view.visible_area is not None else None)}
                for shot in composition.shots for view in shot.objects],
        },
        'diagnostics': baseline.diagnostics,
    })
    prose_ids = {identity for clause in clauses for identity in clause.fact_ids
                 if identity.startswith('L')}
    prose_lines = {int(identity[1:]) for identity in prose_ids}
    prose_lines.update(entry['line'] for entry in used)
    for row in trace['source_lines']:
        if row['line'] in prose_lines and row['status'] in ('UNVERIFIED', 'PARTIAL'):
            row['status'] = 'USED'
            row['reason'] = 'formatted into composition prose'
    trace.update(_coverage(facts, trace['source_lines'], prose_ids))
    return prompt, trace


def main():
    parser = argparse.ArgumentParser(description='Write an explicitly unaccepted experimental candidate')
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--performance', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    prompt, trace = candidate(args.input.read_text(encoding='utf-8-sig'),
                              args.performance.read_text(encoding='utf-8-sig'))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix('.candidate.txt').write_bytes(prompt.encode('utf-8'))
    args.out.with_suffix('.candidate.trace.json').write_text(
        json.dumps(trace, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    report = ['# Experimental candidate: not accepted', '',
              'The strict compiler returned FAIL. This candidate is for manual analysis only.', '',
              '## Unverified and missing content', '',
              '- Camera, staging, visibility, transitions and object relationships are not fully checked.',
              '- Initial-frame composition does not establish a state throughout the entire shot.',
              '- Free-form appearance, environment and performance text carries source quotes but '
              'actor and target attribution is not independently verified.',
              '- Offscreen changes, speech continuity, opening geometry and motion may be incomplete.',
              '- The candidate is not an Appendix A/B quality or text-acceptance claim.', '',
              '## Strict compiler diagnostics', ''] + ['- ' + item for item in trace['diagnostics']]
    args.out.with_suffix('.candidate.unverified.md').write_text('\n'.join(report) + '\n',
                                                                encoding='utf-8')
    print('EXPERIMENTAL_NOT_ACCEPTED; strict validator:', trace['validator_status'])


if __name__ == '__main__':
    main()
