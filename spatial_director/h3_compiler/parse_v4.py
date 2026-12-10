"""Parse the structural boundaries and SSM identity and relation records of V4.

This parser is intentionally incomplete; callers must not use it to create a
final prompt until the remaining critical shot and staging grammars are added.
"""
import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from .ir import CompileError, Entity, Fact, ShotFacts, SpeechEvent, TakeFacts, Visibility

_REQUIRED = ('REFERENCE BINDINGS', 'WORLD LAYOUT', 'CHARACTER STAGING',
             'SHOT COMPOSITIONS', 'APPEARANCE AND PERFORMANCE')
_SPEECH_SCHEMA = 'spatialdirector.speech/1'
_SPEECH_FIELDS = ('event_id', 'actor_id', 'picture', 'language', 'start_s', 'end_s', 'text')
_SHOT = re.compile(r'^SHOT (\S+) \| (\d+(?:\.\d+)?)–(\d+(?:\.\d+)?) s$')
_REL = re.compile(r'^([A-Z_]+)\(([^()]*)\)(?:=([A-Z_0-9]+))?$')
_PICTURE = re.compile(r'<Picture (\d+)>')
_CHARACTER = re.compile(
    r'^(?P<name>.+?)(?: \(Picture (?P<picture>\d+)\))?: horizontal '
    r'(?P<x0><?\d+(?:\.\d+)?)%–(?P<x1><?\d+(?:\.\d+)?)% of frame width; '
    r'vertical (?P<y0><?\d+(?:\.\d+)?)%–(?P<y1><?\d+(?:\.\d+)?)% of frame height; '
    r'apparent height (?P<height><?\d+(?:\.\d+)?)% of frame; (?P<details>.+)$'
)
_SIGNATURES = {
    'LONG_AXIS': ('entity',), 'PARALLEL': ('entity', 'entity'),
    'PERPENDICULAR': ('entity', 'entity'),
    'WALL_GAP': ('entity', 'entity', 'number'),
    'NEAR_WALL': ('entity', 'entity', 'number'),
    'ABOVE_BOUNDS': ('entity', 'entity'), 'INSIDE_BOUNDS': ('entity', 'entity'),
    'BODY_DIRECTION': ('entity', 'direction'),
    'NEAR_LONG_SIDE': ('entity', 'entity', 'direction'),
    'ALONG_FRACTION': ('entity', 'entity', 'number'),
    'BODY_FACING_ALONG': ('entity', 'entity', 'entity'),
    'BODY_FACING_WORKTOP': ('entity', 'entity'),
    'CHARACTER_NEAREST': ('entity', 'entity', 'number'),
}
_DIRECTIONS = {'NORTH', 'SOUTH', 'EAST', 'WEST'}
_FRAME_INTERVAL = re.compile(r'^Rendered interval: frames (\d+)–(\d+) at (\d+(?:\.\d+)?) fps\.$')
_COUNT = re.compile(r'^Visible characters: (none|\d+)\.$')
_SCREEN_BOUNDS = re.compile(
    r'horizontal (?P<x0><?\d+(?:\.\d+)?)%–(?P<x1><?\d+(?:\.\d+)?)% of frame width; '
    r'vertical (?P<y0><?\d+(?:\.\d+)?)%–(?P<y1><?\d+(?:\.\d+)?)% of frame height'
)
_SCREEN_DEPTH = re.compile(r'(visible surface camera-space depth|camera centre depth) '
                           r'(<?\d+(?:\.\d+)?)(?:–(<?\d+(?:\.\d+)?))? m')
_EVENT = re.compile(r'^- (\d+(?:\.\d+)?) s: (.+)\.$')
_EVENT_STATUS = {
    'leaves the real frame but remains in the peripheral view': Visibility.PERIPHERAL,
    'becomes fully hidden': Visibility.OCCLUDED,
    'moves behind the camera': Visibility.BEHIND_CAMERA,
    'visibility becomes unresolved': Visibility.UNRESOLVED,
    'leaves the frame': Visibility.OUTSIDE_VIEW,
    'enters the real frame from the periphery': None,
    'enters the frame': None,
    'becomes visible from behind the occluding geometry': None,
    'comes into view from behind the camera': None,
    'visibility becomes resolved and visible': None,
}
_OFFSCREEN = {
    'Peripheral (outside the real frame, inside the extended view):': Visibility.PERIPHERAL,
    'Occluded:': Visibility.OCCLUDED,
    'Placement bounds behind the camera:': Visibility.BEHIND_CAMERA,
    'Outside the analyzed view:': Visibility.OUTSIDE_VIEW,
    'Visibility unresolved:': Visibility.UNRESOLVED,
}


def _sections(lines):
    sections = {}
    active = None
    for number, line in enumerate(lines, 1):
        if active == 'APPEARANCE AND PERFORMANCE':
            if line == '[/APPEARANCE AND PERFORMANCE]':
                active = None
            else:
                sections['APPEARANCE AND PERFORMANCE'].append((number, line))
            continue
        for name in _REQUIRED:
            if line == f'[{name}]':
                if active or name in sections:
                    raise CompileError(f'duplicate or nested section {name} at line {number}')
                sections[name] = []
                active = name
                break
            if line == f'[/{name}]':
                if active != name:
                    raise CompileError(f'unmatched section {name} at line {number}')
                active = None
                break
        else:
            if active:
                sections[active].append((number, line))
    if active or any(name not in sections for name in _REQUIRED):
        raise CompileError('missing or unclosed required V4 section')
    return sections


def _parse_speech_block(text, entities, shots):
    """Read the optional machine-readable speech block.

    Returns ``(events, complete, unresolved)``; ``events is None`` means the
    package predates the block and the caller must use the legacy prose path.
    """
    start_match = re.search(r'(?m)^\[SPEECH EVENTS\]\s*$', text)
    if start_match is None:
        return None, True, ()
    close_match = re.search(r'(?m)^\[/SPEECH EVENTS\]\s*$', text[start_match.end():])
    if close_match is None:
        raise CompileError('unclosed [SPEECH EVENTS] block')
    body = text[start_match.end():start_match.end() + close_match.start()].strip()
    if re.search(r'(?m)^\[SPEECH EVENTS\]\s*$', text[start_match.end() + close_match.end():]):
        raise CompileError('duplicate [SPEECH EVENTS] block')
    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        raise CompileError('invalid [SPEECH EVENTS] JSON') from exc
    if not isinstance(data, dict) or data.get('schema') != _SPEECH_SCHEMA:
        raise CompileError('unsupported [SPEECH EVENTS] schema')
    raw_events = data.get('events')
    if not isinstance(raw_events, list):
        raise CompileError('[SPEECH EVENTS] events must be an array')
    complete = data.get('complete', True)
    unresolved = data.get('unresolved', [])
    if not isinstance(complete, bool) or not isinstance(unresolved, list):
        raise CompileError('invalid [SPEECH EVENTS] completeness fields')
    by_id = {entity.source_id: entity for entity in entities}
    take_start = shots[0].start_s
    take_end = shots[-1].end_s
    events = []
    seen = set()
    for item in raw_events:
        if not isinstance(item, dict):
            raise CompileError('speech event must be an object')
        missing = set(_SPEECH_FIELDS) - item.keys()
        extra = item.keys() - set(_SPEECH_FIELDS) - {
            'source_quote', 'actor_name', 'original_start_s', 'original_end_s', 'addressee'}
        if missing or extra:
            raise CompileError(f'speech event fields: missing {sorted(missing)}, unknown {sorted(extra)}')
        event_id = item['event_id']
        actor_id = item['actor_id']
        actor_name = item.get('actor_name')
        picture = item['picture']
        language = item['language']
        speech_text = item['text']
        source_quote = item.get('source_quote')
        if not isinstance(event_id, str) or not event_id.strip() or event_id in seen:
            raise CompileError('speech event_id must be unique and non-empty')
        seen.add(event_id)
        actor = by_id.get(actor_id)
        if actor is None and isinstance(actor_name, str) and actor_name.strip():
            matches = [entity for entity in entities
                       if entity.kind == 'character' and entity.name == actor_name]
            if len(matches) == 1:
                actor = matches[0]
        if actor is None:
            matches = [entity for entity in entities
                       if entity.kind == 'character' and entity.picture == picture]
            if len(matches) == 1:
                actor = matches[0]
        if actor is None or actor.kind != 'character':
            raise CompileError(f'unknown speech actor {actor_id!r}')
        actor_id = actor.source_id
        if not isinstance(picture, int) or isinstance(picture, bool) or picture <= 0:
            raise CompileError('speech picture must be a positive integer')
        if actor.picture is not None and actor.picture != picture:
            raise CompileError(f'speech Picture {picture} does not match actor {actor_id!r}')
        if not isinstance(language, str) or not language.strip():
            raise CompileError('speech language must be non-empty')
        if not isinstance(speech_text, str) or not speech_text.strip():
            raise CompileError('speech text must be non-empty')
        if source_quote is not None and (not isinstance(source_quote, str) or not source_quote.strip()):
            raise CompileError('speech source_quote must be a non-empty string or null')
        try:
            start_s = Decimal(str(item['start_s']))
            end_s = Decimal(str(item['end_s']))
        except (InvalidOperation, TypeError, ValueError) as exc:
            raise CompileError('invalid speech time') from exc
        if not start_s.is_finite() or not end_s.is_finite() or start_s >= end_s:
            raise CompileError('invalid speech interval')
        if start_s < take_start or end_s > take_end:
            raise CompileError('speech interval is outside the take')
        events.append(SpeechEvent(event_id, actor_id, picture, language.strip(), speech_text,
                                  start_s, end_s, source_quote))
    return tuple(events), complete, tuple(str(item) for item in unresolved)


def parse_v4(text: str) -> TakeFacts:
    original = text
    text = text.lstrip('\ufeff').replace('\r\n', '\n').replace('\r', '\n')
    lines = text.splitlines()
    sections = _sections(lines)
    author_start = sections['APPEARANCE AND PERFORMANCE'][0][0] if sections['APPEARANCE AND PERFORMANCE'] else len(lines) + 1
    entities = []
    registry = False
    cameras = False
    for number, line in enumerate(lines, 1):
        if number >= author_start:
            break
        if line == '[ENTITY REGISTRY]':
            if registry or entities:
                raise CompileError('duplicate entity registry')
            registry = True
            continue
        if line == '[/ENTITY REGISTRY]':
            registry = False
        if not registry:
            continue
        if line.startswith('CAMERAS ('):
            cameras = True
        parts = [part.strip() for part in line.split('|')]
        if cameras or len(parts) != 9 or parts[0] == 'CODE':
            continue
        code, source, name, kind, _, _, _, _, picture = parts
        match = _PICTURE.fullmatch(picture)
        entities.append(Entity(source, name, kind, int(match[1]) if match else None, code, number))
    if not entities:
        for number, line in sections['REFERENCE BINDINGS']:
            match = re.fullmatch(r'(.+?): Picture (\d+); ([^.]+) mannequin\.', line)
            if match:
                name, picture, _ = match.groups()
                entities.append(Entity(name, name, 'character', int(picture), None, number))
    for key in ('source_id', 'name', 'code'):
        values = [getattr(e, key) for e in entities if getattr(e, key) is not None]
        if len(values) != len(set(values)):
            raise CompileError(f'ambiguous entity {key}')
    by_code = {entity.code: entity.source_id for entity in entities}
    facts = []
    unparsed = []
    graph = False
    for number, line in enumerate(lines, 1):
        if number >= author_start:
            break
        if line == '[RELATION GRAPH]':
            graph = True
            continue
        if line == '[/RELATION GRAPH]':
            graph = False
        if not graph:
            continue
        match = _REL.fullmatch(line)
        if not match:
            if line.strip():
                unparsed.append(f'UNPARSED_NONCRITICAL line {number}: {line}')
            continue
        relation, arguments, value = match.groups()
        args = tuple(part.strip() for part in arguments.split(','))
        signature = _SIGNATURES.get(relation)
        if relation in ('PARALLEL', 'PERPENDICULAR') and len(args) >= 2:
            signature = ('entity',) * len(args)
        elif relation.startswith('ORDER_'):
            signature = ('entity',) * len(args)
        elif relation == 'SHORT_WALL_NEAREST':
            signature = ('entity',) * (len(args) - 1) + ('number',)
        if signature is None:
            unparsed.append(f'UNPARSED_NONCRITICAL line {number}: {line}')
            continue
        if len(signature) != len(args):
            raise CompileError(f'invalid {relation} argument count at line {number}')
        parsed = []
        for arg, kind in zip(args, signature):
            if kind == 'entity':
                if arg not in by_code:
                    raise CompileError(f'unknown entity code {arg} at line {number}')
                parsed.append(by_code[arg])
            elif kind == 'number':
                try:
                    number_value = Decimal(arg)
                    if not number_value.is_finite():
                        raise InvalidOperation
                    parsed.append(number_value)
                except InvalidOperation as exc:
                    raise CompileError(f'invalid number at line {number}') from exc
            else:
                if arg not in _DIRECTIONS:
                    raise CompileError(f'unknown direction {arg} at line {number}')
                parsed.append(arg)
        subjects = tuple(arg for arg, kind in zip(parsed, signature) if kind == 'entity')
        facts.append(Fact(f'L{number}', subjects, relation, (tuple(parsed), value), None,
                          'semantic', 'reported relation', None, None, None,
                          (number,), 'reported'))
    shots = []
    current = None
    for number, line in sections['SHOT COMPOSITIONS']:
        match = _SHOT.fullmatch(line)
        if match:
            if current:
                shots.append(ShotFacts(*current[:4], tuple(current[4])))
            shot_id, start, end = match.groups()
            start, end = Decimal(start), Decimal(end)
            if end <= start:
                raise CompileError(f'invalid shot interval at line {number}')
            current = [shot_id, start, end, number, []]
        elif current:
            current[4].append((number, line))
    if current:
        shots.append(ShotFacts(*current[:4], tuple(current[4])))
    if not shots or len({shot.id for shot in shots}) != len(shots):
        raise CompileError('missing or duplicate shots')
    if any(a.end_s != b.start_s for a, b in zip(shots, shots[1:])):
        raise CompileError('shot intervals are not contiguous')
    characters = {entity.name: entity for entity in entities if entity.kind == 'character'}
    for shot in shots:
        character_section = False
        expected_count = None
        actual_count = 0
        offscreen = None
        movement_section = False
        object_section = None
        for number, line in shot.lines:
            frame = _FRAME_INTERVAL.fullmatch(line)
            if frame:
                first, last, fps = frame.groups()
                if int(last) < int(first) or Decimal(fps) <= 0:
                    raise CompileError(f'invalid rendered interval at line {number}')
                facts.append(Fact(f'L{number}', (), 'FRAME_INTERVAL',
                                  (int(first), int(last), Decimal(fps)), 'frames',
                                  'semantic', 'rendered frame interval', shot.id,
                                  shot.start_s, shot.end_s, (number,), 'reported'))
            if line == 'CHARACTERS':
                character_section = True
                continue
            if line in ('SPANS MULTIPLE DEPTH ZONES:', 'FOREGROUND:', 'MIDGROUND:',
                        'BACKGROUND:', 'UNCONFIRMED SURFACE DEPTH:',
                        'EQUIPMENT ORDER IN THIS SHOT:', 'SPATIAL OPENINGS / REFERENCE PLANES:',
                        'OFFSCREEN', 'SCREEN MAP'):
                character_section = False
                object_section = line if line in ('SPANS MULTIPLE DEPTH ZONES:', 'FOREGROUND:',
                                                   'MIDGROUND:', 'BACKGROUND:',
                                                   'UNCONFIRMED SURFACE DEPTH:') else None
                if line != 'OFFSCREEN':
                    offscreen = None
            if object_section and line.startswith('- '):
                entry = line[2:]
                entity = next((e for e in sorted(entities, key=lambda e: -len(e.name))
                               if entry.startswith(e.name + ':') or entry.startswith(e.name + ' — ')), None)
                bounds = _SCREEN_BOUNDS.search(entry)
                if entity is not None and bounds:
                    def bound(token):
                        return ('lt' if token.startswith('<') else 'exact', Decimal(token.lstrip('<')))
                    values = tuple(bound(bounds[name]) for name in ('x0', 'x1', 'y0', 'y1'))
                    status = Visibility.VISIBLE_PROXY if object_section == 'UNCONFIRMED SURFACE DEPTH:' else Visibility.VISIBLE_RASTER
                    depth = _SCREEN_DEPTH.search(entry)
                    depth_value = (depth[1], tuple(bound(value) for value in depth.groups()[1:] if value)) if depth else None
                    facts.append(Fact(f'L{number}', (entity.source_id,), 'OBJECT_SCREEN_BOUNDS',
                                      (status, values, depth_value), '%', 'screen',
                                      'initial screen bounds and reported depth', shot.id,
                                      shot.start_s, shot.start_s, (number,), 'reported'))
            count = _COUNT.fullmatch(line)
            if count and character_section:
                if expected_count is not None:
                    raise CompileError(f'duplicate character count in {shot.id}')
                expected_count = 0 if count[1] == 'none' else int(count[1])
                continue
            if line in _OFFSCREEN:
                offscreen = _OFFSCREEN[line]
                character_section = False
                continue
            if line == 'MOVEMENT AND CHANGES':
                offscreen = None
                character_section = False
                movement_section = True
                continue
            if line == 'SCREEN MAP':
                movement_section = False
            if movement_section:
                event = _EVENT.fullmatch(line)
                if event:
                    when = Decimal(event[1])
                    if not shot.start_s <= when <= shot.end_s:
                        raise CompileError(f'event outside shot at line {number}')
                    description = event[2]
                    if description.startswith('visible character screen order becomes '):
                        unparsed.append(f'UNVERIFIED line {number}: reported screen order is not based on bounds')
                    else:
                        for entity in sorted(entities, key=lambda e: -len(e.name)):
                            prefix = entity.name + ' '
                            if description.startswith(prefix):
                                change = description[len(prefix):]
                                if change in _EVENT_STATUS:
                                    status = _EVENT_STATUS[change]
                                    facts.append(Fact(f'L{number}', (entity.source_id,), 'VISIBILITY_CHANGE',
                                                      status if status is not None else change, None, 'screen',
                                                      'reported visibility transition', shot.id, when, when,
                                                      (number,), 'reported' if status is not None else 'unresolved'))
                                break
            if offscreen and line.startswith('- '):
                entry = line[2:]
                matches = [entity for entity in entities if entry.startswith(entity.name + ':')]
                if matches:
                    entity = max(matches, key=lambda e: len(e.name))
                    facts.append(Fact(f'L{number}', (entity.source_id,), 'VISIBILITY',
                                      (offscreen, entry[len(entity.name) + 1:].strip()), None,
                                      'screen', 'initial visibility status', shot.id,
                                      shot.start_s, shot.start_s, (number,), 'reported'))
            match = _CHARACTER.fullmatch(line)
            if not match or not character_section:
                continue
            entity = characters.get(match['name'])
            picture = int(match['picture']) if match['picture'] else None
            if entity is None or entity.picture != picture:
                raise CompileError(f'unknown or conflicting character at line {number}')
            actual_count += 1
            # A leading bound is retained alongside the Decimal: it is not exact zero.
            def bound(token):
                return ('lt' if token.startswith('<') else 'exact', Decimal(token.lstrip('<')))
            values = tuple(bound(match[name]) for name in ('x0', 'x1', 'y0', 'y1', 'height'))
            facts.append(Fact(f'L{number}', (entity.source_id,), 'CHARACTER_BOUNDS',
                              values, '%', 'screen', 'frame bounds and apparent height',
                              shot.id, shot.start_s, shot.start_s, (number,), 'reported'))
        if expected_count is None or expected_count != actual_count:
            raise CompileError(f'character count mismatch in {shot.id}: expected {expected_count}, parsed {actual_count}')
    limitations = ('Critical staging, shot visibility, motion and dialogue grammars are not implemented.', *unparsed)
    source_sections = [(name, tuple(sections[name])) for name in _REQUIRED]
    ssm_start = next((i for i, line in enumerate(lines[:author_start - 1])
                      if line == '[SPATIAL SYMBOLIC MAP v1.0]'), None)
    if ssm_start is not None:
        ssm_end = next((i for i in range(ssm_start + 1, min(author_start - 1, len(lines)))
                        if lines[i] == '[/SPATIAL SYMBOLIC MAP]'), None)
        if ssm_end is None:
            raise CompileError('unclosed spatial symbolic map')
        source_sections.insert(3, ('SPATIAL SYMBOLIC MAP',
                                  tuple((i + 1, lines[i]) for i in range(ssm_start, ssm_end + 1))))
    speech_events, speech_complete, speech_unresolved = _parse_speech_block(text, entities, shots)
    return TakeFacts(tuple(entities), tuple(facts), tuple(shots),
                     '\n'.join(line for _, line in sections['APPEARANCE AND PERFORMANCE']),
                     hashlib.sha256(original.encode('utf-8')).hexdigest(), limitations,
                     tuple(source_sections), speech_events=speech_events,
                     speech_complete=speech_complete, speech_unresolved=speech_unresolved)
