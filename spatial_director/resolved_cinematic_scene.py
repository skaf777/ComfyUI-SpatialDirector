"""Format the resolved scene for a downstream cinematic prompt compiler.

This module reads the Render fact registry and its already collected frame states.
It does not project geometry, render images or modify the semantic fact contract.
"""
from dataclasses import dataclass, replace
from decimal import Decimal
import json
import math
import re

from .h3_compiler.ir import CompileError
from .h3_compiler.parse_v4 import _parse_speech_block
from .speech_events import _generated_block, normalize_speech_block
from .semantic_v2.author import likeness
from .semantic_v2.ontology import Predicate
from .semantic_v2.planner import plan_facts
from .semantic_v2.realize import Realizer, _join, _m, _span, _the, _w
from .semantic_v2.validator import validate
from .spatial_facts import pose_key
from .spatial_relationships import (axis_relation, footprint_axes, footprint_side,
                                    local_station, nearest_footprint_point, ray_distance,
                                    unit_xz)


@dataclass(frozen=True)
class ResolvedScene:
    text: str
    sources: tuple
    diagnostics: tuple
    context_status: str = 'INCOMPLETE'


RCS_VERSION = '2.1'


@dataclass(frozen=True)
class StoryboardDirection:
    start: Decimal
    end: Decimal
    text: str
    shot: int
    actor_id: str | None = None
    target_id: str | None = None
    source_text: str = ""
    timed: bool = False


_CLOCK = r'\d{2}:\d{2}(?:\.\d+)?'
_SHOT = re.compile(r'^Shot\s+(\d+)\s*\|\s*(' + _CLOCK + r')\s*[–—\-]\s*(' + _CLOCK + r')\s*\|[^|]*\|(.*)$', re.I)


def _seconds(value):
    minutes, seconds = value.split(':')
    return Decimal(minutes) * 60 + Decimal(seconds)


def _direction_interval(text, start, end):
    clock = re.match(r'^\s*(from|at)\s+(' + _CLOCK + r')', text, re.I)
    scalar = re.match(r'^\s*(from|at)\s+(\d+(?:\.\d+)?)\s*s\b', text, re.I) if not clock else None
    found = clock or scalar
    if not found:
        return start, end
    when = _seconds(found.group(2)) if clock else Decimal(found.group(2))
    if found.group(1).lower() == 'at':
        return when, when
    return when, end


def _english_entities(registry):
    """Use declared English names where possible, retaining distinct identities."""
    vocabulary = {
        'стена': 'Wall',
        'стул': 'Chair',
        'микроскоп': 'Microscope',
        'дисплей настенный': 'Wall display',
        'рабочие мониторы': 'Work monitors',
        'тумба с оборудованием': 'Equipment cabinet',
        'стол с оборудованием': 'Equipment table',
    }
    used = {e.label.casefold() for e in registry.entities if e.label.isascii()}
    entries, diagnostics = [], []
    for entity in registry.entities:
        label = entity.label
        if entity.is_character or label.isascii():
            entries.append(entity)
            continue
        match = re.match(r'^(.*?)(?:\s*\((\d+)\))?$', label.strip())
        bare = match.group(1).strip().rstrip('.').casefold()
        suffix = f' ({match.group(2)})' if match.group(2) else ''
        translated = vocabulary.get(bare)
        if translated is None and 'холодильник' in bare:
            translated = ('Glass-fronted refrigerator' if 'стеклянн' in bare else 'Refrigerator')
            if 'бутыл' in bare:
                translated += ' with ' + ('white bottles' if 'бел' in bare else 'bottles')
        if translated is None and 'консол' in bare:
            translated = ('Built-in ' if 'вмонтир' in bare else '') + ('wall ' if 'стен' in bare else '') + 'console panels'
        if translated is None:
            kind = {'wall': 'Wall', 'opening': 'Opening', 'placeholder': 'Passage'}.get(entity.kind, 'Object')
            number = 1
            while f'{kind} {number}'.casefold() in used:
                number += 1
            translated = f'{kind} {number}'
            diagnostics.append(f'{label}: no English name supplied; using {translated}.')
        else:
            translated += suffix
            if translated.casefold() in used:
                base, number = translated, 2
                while f'{base} ({number})'.casefold() in used:
                    number += 1
                translated = f'{base} ({number})'
        used.add(translated.casefold())
        entries.append(replace(entity, label=translated))
    return replace(registry, entities=tuple(entries)), diagnostics


def _storyboard_directions(text, original_events, characters):
    """Keep whole authored sentences; never infer a subject from an object name."""
    directions, omitted = [], []
    for line in _section(text, 'TAKE PROMPT').splitlines():
        match = _SHOT.match(line.strip())
        if not match:
            continue
        number, start, end, description = match.groups()
        start, end = _seconds(start), _seconds(end)
        if end <= start:
            omitted.append(f'Storyboard shot {number}: invalid authored interval.')
            continue
        # Do not split quoted dialogue or decimal timestamps into sentences.
        sentences, beginning, quoted = [], 0, False
        for i, char in enumerate(description):
            if char == '"':
                quoted = not quoted
            if (not quoted and char in '.!?' and i + 1 < len(description)
                    and description[i + 1].isspace()
                    and not (char == '.' and i and description[i - 1].isdigit())):
                sentences.append(description[beginning:i + 1].strip())
                beginning = i + 1
        sentences.append(description[beginning:].strip())
        sentences = [part.strip() for sentence in sentences for part in re.split(
            r';\s*(?=(?:At|From)\s+(?:' + _CLOCK + r'|\d+(?:\.\d+)?\s*s)\b)', sentence, flags=re.I)]
        for sentence in sentences:
            if not sentence:
                continue
            clean = _plain_names(sentence)
            # A leading name is only a subject when it begins the sentence;
            # references after prepositions or in subordinate clauses are not.
            subject = re.sub(r'^(?:At|From)\s+(?:' + _CLOCK + r'|\d+(?:\.\d+)?\s*s)\s*[, ]*', '', clean, flags=re.I)
            matches = [c for c in characters if re.match(
                r'^' + re.escape(c.label) + r"(?:['’]s|\b)", subject, re.I)]
            actor = matches[0] if len(matches) == 1 else None
            picture = re.match(r'^<Picture\s+(\d+)>', sentence, re.I)
            if picture and not actor:
                matches = [c for c in characters if c.picture == int(picture.group(1))]
                actor = matches[0] if len(matches) == 1 else None
            if actor and any(re.search(r'\b(?:and|while|but)\s+' + re.escape(c.label) + r'\b', subject, re.I)
                             for c in characters if c.source_id != actor.source_id):
                actor = None
            if ';' in subject:
                actor = None
            targets = [c for c in characters if re.search(
                r'\b(?:toward|towards|at|to)\s+' + re.escape(c.label) + r'\b', clean, re.I)]
            target = targets[0] if len(targets) == 1 else None
            event_start, event_end = _direction_interval(sentence, start, end)
            if event_end < event_start:
                omitted.append(f'Storyboard shot {number}: action time lies outside its authored interval.')
                continue
            directions.append(StoryboardDirection(event_start, event_end, sentence.rstrip('.'),
                                                   int(number), actor.source_id if actor else None,
                                                   target.source_id if target else None, sentence,
                                                   bool(re.match(r'^(?:from|at)\s+(?:' + _CLOCK + r'|\d+(?:\.\d+)?\s*s)', sentence, re.I))))
    return directions, omitted


def _section(text, name):
    match = re.search(r'(?ms)^\[' + re.escape(name) + r'\]\s*\n(.*?)(?=^\[|\Z)', text or '')
    return match.group(1).strip() if match else ''


def _author(registry, original):
    source = original or registry.author_text or ''
    scene = _section(source, 'SCENE LOCK')
    take = _section(source, 'TAKE PROMPT')
    scene = re.split(r'(?m)^[ \t]*WORLD SPATIAL RELATIONS[ \t]*\r?$', scene, 1)[0]
    paragraphs = re.split(r'\n\s*\n', scene)
    environment = ' '.join(p.strip().replace('\n', ' ') for p in paragraphs
                           if p.strip() and not p.lstrip().startswith(
                               ('<Picture ', 'Initial staging:', 'SOURCE AUTHORITY:')))
    events = []
    for match in re.finditer(r'(?im)^At\s+(\d+(?:\.\d+)?)\s*s\s*,\s*(.+?)(?=\n\s*\n|\n\[|\Z)', take, re.S):
        when = Decimal(match.group(1))
        sentences = re.split(r'(?<=[.!?])\s+', re.sub(r'\s+', ' ', match.group(2).strip()))
        # Authored camera/station/body directions are not resolved geometry.
        allowed = [s for s in sentences if not re.search(
            r'\b(?:stands?|standing|station|body facing|torso|north|south|east|west|camera|framing|shot|walks?|steps?|moves? (?:across|toward|away))\b', s, re.I)]
        allowed = [s for s in allowed if not re.search(r'\b(?:finishes? (?:her|his|their) question at once)\b', s, re.I)]
        if allowed:
            events.append((when, ' '.join(allowed)))
    addressee = re.search(r'(?im)^ADDRESSEE:\s*<Picture\s+(\d+)>', take)
    initial = take.split('\n\n', 1)[0]
    gestures = []
    gesture_pattern = re.compile(r'\b(?:one hand|(?:her|his|their) (?:black |white |armoured |black armoured )*(?:hands|hand|gloves|gaze|eyes))\s+(?:resting|folded|off|on|fixed|directly on|remain(?:s)?)[^.,;]*', re.I)
    for sentence in re.split(r'(?<=[.!?])\s+', re.sub(r'\s+', ' ', initial)):
        picture = re.search(r'<Picture\s+(\d+)>', sentence)
        if not picture:
            continue
        for gesture in gesture_pattern.finditer(sentence):
            gestures.append((int(picture.group(1)), gesture.group(0).strip()))
    sound = [s for s in re.split(r'(?<=[.!?])\s+', re.sub(r'\s+', ' ', initial))
             if re.search(r'\b(?:quiet|soundscape|ambient sound|music)\b', s, re.I)
             and not re.search(r'\b(?:north|south|east|west|camera|standing|facing)\b', s, re.I)]
    return scene, environment, events, int(addressee.group(1)) if addressee else None, gestures, sound


def _metadata(text):
    if not text or not text.strip():
        return {}, []
    try:
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError('expected an object')
        return data, []
    except (ValueError, TypeError) as exc:
        return {}, [f'reference metadata is invalid: {exc}']


def _rcs_speech(registry, storyboard_text):
    try:
        if not registry.shots:
            raise CompileError('shot timing is unavailable')
        data = _generated_block(storyboard_text)
        if data is None:
            return (), False, ('[SPEECH EVENTS] block is missing from STORYBOARD_RESULT',), None
        characters = registry.characters()
        data = normalize_speech_block(
            data, {e.source_id: e.picture for e in characters},
            {e.source_id for e in characters}, start_s=registry.shots[0].start_s,
            end_s=registry.shots[-1].end_s)
        events, complete, unresolved = _parse_speech_block(
            storyboard_text, registry.entities, registry.shots, normalized=data)
        for item in data['events']:
            addressee = item.get('addressee')
            if addressee is not None and not isinstance(addressee, str):
                raise CompileError('speech addressee must be a string')
            if addressee and addressee.strip():
                key = addressee.strip().casefold()
                matches = [entity for entity in registry.characters()
                           if key in (entity.source_id.casefold(), entity.label.casefold(), entity.name.casefold())]
                if len(matches) != 1:
                    raise CompileError(f'unknown or ambiguous speech addressee {addressee!r}')
        return events, complete, unresolved, data
    except (CompileError, TypeError, ValueError) as exc:
        return (), False, (f'invalid [SPEECH EVENTS] contract: {exc}',), None


def _speech_addressees(data, characters):
    if data is None:
        return {}
    by_name = {name.casefold(): item.label for item in characters for name in (item.label, item.name)}
    by_id = {item.source_id.casefold(): item.label for item in characters}
    result = {}
    for event in data.get('events', ()):
        if not isinstance(event, dict):
            continue
        addressee = event.get('addressee')
        if isinstance(addressee, str) and addressee.strip():
            key = addressee.strip().casefold()
            if key in by_name or key in by_id:
                result[str(event.get('event_id') or '')] = by_name.get(key) or by_id.get(key)
    return result


def _time(value):
    return f'{Decimal(value):.3f}'


def _event_time(value):
    value = Decimal(value)
    return f'{value:.{max(3, -value.as_tuple().exponent)}f}'


def _fps_text(fps):
    value = Decimal(fps)
    if value == value.to_integral_value():
        return str(int(value))
    return f'{value.normalize():f}'


def _take_name(scene, metadata):
    """The authored take label, never a guessed scene name."""
    declared = metadata.get('take_name')
    if isinstance(declared, str) and declared.strip():
        return declared.strip()
    found = re.search(r'\b([A-Z][A-Z0-9]*(?:[- ][A-Z0-9]+)*)\s+'
                      r'(?:[Bb]ioresearch\s+)?[Ll]aboratory\b', scene or '')
    return found.group(1) if found else 'Resolved take'


def _picture_clauses(text):
    """Authored clauses that introduce one or two Pictures, keyed by picture."""
    result = {}
    for clause in re.split(r'(?<=[.;])\s+', re.sub(r'\s+', ' ', text or '')):
        clause = clause.strip().strip(';.')
        numbers = [int(item) for item in re.findall(r'<Picture\s+(\d+)>', clause)]
        if not numbers:
            continue
        unique = list(dict.fromkeys(numbers))
        if len(unique) > 2:
            continue  # A bare list of references, not a description of one picture.
        if len(unique) > 1 and clause.find('<Picture') > 0:
            continue
        for number in unique:
            result.setdefault(number, clause)
    return result


def _environment_identity(scene, pictures, take_name, number):
    clauses = _picture_clauses(scene)
    parts, used = [], set()
    for picture in pictures:
        clause = clauses.get(picture)
        if clause:
            if clause in used:
                continue
            used.add(clause)
            parts.append(clause)
        else:
            parts.append(f'<Picture {picture}> appearance reference')
    label = take_name if take_name != 'Resolved take' else 'Environment'
    return f'{label} | <Subject {number}> | ' + '; '.join(parts) + '.'


def _task_line(video, has_audio_reference, has_performance):
    reference = f'<Video {video["number"]}>' if video.get('number') else 'the resolved scene card'
    task = 'Task: Ref2VA reference generation' + (' + audio reference' if has_audio_reference else '')
    parts = [task + '.',
             f'Pictures define appearance; {reference} specifies the spatial and cinematic structure.',
             'All positions, shot boundaries and body orientations below are resolved for this take.']
    if has_performance:
        parts.append('Performance is authored, not a reconstruction of mannequin facial expressions.')
    parts.append("Screen left/right always means the viewer's screen; anatomical left/right means "
                 "the character's own side.")
    parts.append('Depth values are optical-axis depths, not distance from the lens. Time intervals '
                 'use seconds from the beginning of the take.')
    return ' '.join(parts)


def _height_pct(fact):
    value = fact.typed_value()
    extent = float(value.y_max - value.y_min) * 100
    rounded = round(extent)
    if rounded == 0 and extent > 0:
        return f'{extent:.1f}'
    if extent == 0:
        return '0'
    return str(int(rounded))


def _cast_line(member, height, view=None, side_phrase='', nearest=None, occlusion='',
               region=''):
    span = str(member['span_x']).replace('%–', '–')
    line = (f"{member['label']} | <Subject {member['subject']}> | Picture {member['picture']} | "
            f"screen {span}{' (approx.)' if member.get('proxy_bounds') else ''}, "
            f"height about {height}%")
    if region in ('left', 'centre', 'right'):
        line += f', screen-{region} region'
    if member.get('depth') is not None:
        line += f", optical-axis depth {_m(member['depth'])}"
    if view is not None and view.camera_distance_m is not None:
        line += f", about {_m(view.camera_distance_m)} from the camera"
    line += '.'
    view_text = member.get('view') or ''
    found = re.match(r'from (.+) in a (.+) view$', view_text)
    if found:
        side, kind = found.group(1), found.group(2)
        if side == 'behind' and kind == 'rear':
            view_text = 'rear view'
        elif side == 'the front' and kind == 'frontal':
            view_text = 'frontal view'
        else:
            side = side.replace('their ', 'the ')
            view_text = f'{kind} from {side}'
    physical = (f'faces {view.body_world_direction}' if view is not None
                and view.body_world_direction else 'not resolved')
    line += f' Physical orientation: {physical}.'
    line += f' Camera view: {view_text or "not resolved"}.'
    if view is not None and view.body_screen_direction:
        screen = _SCREEN_DIRECTION.get(view.body_screen_direction,
                                       view.body_screen_direction)
        line += f' Projected body direction on screen: {screen}.'
    if member.get('crop'):
        line += (' Frame crop: running off the ' + _join(member['crop']) + ' edge' +
                 ('s' if len(member['crop']) > 1 else '') + '.')
    anchors = []
    if member.get('station'):
        anchors.append('physical station ' + member['station'])
    if side_phrase:
        anchors.append(side_phrase)
    if nearest is not None:
        label, gap = nearest
        anchors.append('nearest equipment: ' + label +
                       (f', {_m(gap)} footprint gap' if gap is not None
                        else ', footprint gap unresolved'))
    if occlusion:
        anchors.append('occlusion: ' + occlusion)
    if anchors:
        line += ' Anchors: ' + '; '.join(anchors) + '.'
    return line


_ABSENCE_TEXT = {
    'outside': 'outside actual frame',
    'behind': 'behind the camera',
    'hidden': 'not confirmed visible; hidden by foreground geometry',
    'unresolved': 'no confirmed visible pixels; near-plane status unresolved at the opening frame',
}


def _absence_lines(groups, entities, numbers):
    by_name = {entity.label.casefold(): entity for entity in entities.values()}
    lines = []
    for key in ('outside', 'behind', 'hidden', 'unresolved'):
        for label in groups.get(key) or ():
            entity = by_name.get(str(label).casefold())
            if entity is None:
                continue
            text = _ABSENCE_TEXT[key]
            if key in ('outside', 'behind') and entity.source_id not in groups.get('_moving', ()):
                station = groups.get('_station', {}).get(entity.source_id)
                if station:
                    text += '; still ' + station
            lines.append(f"{entity.label} | <Subject {numbers.get(entity.source_id, '?')}> | "
                         f"Picture {entity.picture if entity.picture is not None else 'unassigned'} | "
                         f"{text}.")
    return lines


def _wall_staging_lines(realizer, characters):
    lines = []
    order = {'ahead': 0, 'behind': 1, 'anatomical_left': 2, 'anatomical_right': 3}
    directions = {'ahead': 'ahead', 'behind': 'behind',
                  'anatomical_left': 'to the anatomical left',
                  'anatomical_right': 'to the anatomical right'}
    for entity in characters:
        facts = [fact for fact in realizer.facts(Predicate.RELATIVE_POSITION, entity.source_id)
                 if fact.typed_value().relation == 'wall_relation' and fact.typed_value().parent_id]
        facts.sort(key=lambda fact: order.get(fact.typed_value().vertical_relation, 9))
        parts = []
        for fact in facts:
            value = fact.typed_value()
            side = realizer._wall_sides.get(value.parent_id, 'internal')
            wall = f'the {side} wall' if side != 'internal' else 'the internal wall'
            picture = realizer._wall_picture(realizer.entities[value.parent_id])
            if picture:
                wall += f' (<Picture {picture}>)'
            direction = directions.get(value.vertical_relation, value.vertical_relation)
            parts.append(f'{wall} about {_w(value.distance_to_end_m)} {direction}')
        if parts:
            lines.append(f"Walls around {entity.label} (character centre to wall): "
                         + _join(parts) + '.')
    return lines


def _nearest_equipment_line(fragments):
    rows = []
    for fragment in fragments:
        if fragment.template_id != 'nearest_equipment_v1':
            continue
        values = fragment.parameters
        gaps = _join(values['distances'])
        rows.append(f"{_the(values['object'])} is closest to {_join(values['subjects'])} "
                    f"({gaps} footprint gap{'s' if len(values['distances']) > 1 else ''})")
    return ('Nearest working equipment: ' + '; '.join(rows) + '.') if rows else ''


_WEAK = {'the', 'a', 'an', 'her', 'his', 'their', 'and', 'with', 'of', 'to', 'in', 'on', 'at',
         'is', 'are', 'was', 'were', 'remains', 'remain', 'stays', 'stay', 'does', 'do',
         'not', 'no', 'from', 'for', 'as', 'by', 'it', 'its'}


def _tokens(text):
    return {word for word in re.findall(r"[a-z0-9']+", str(text).casefold()) if word not in _WEAK}


def _dedupe(items):
    """Drop a later sentence that restates an earlier one in different words."""
    kept = []
    for text in items:
        tokens = _tokens(text)
        if tokens and any(len(tokens & _tokens(other)) / len(tokens | _tokens(other)) >= 0.7
                          for other in kept):
            continue
        kept.append(text)
    return kept


def _plain_names(text):
    text = re.sub(r'<Picture\s+\d+>\s*[—–-]\s*([\w\'-]+)', r'\1', text or '')
    return re.sub(r'\s+', ' ', re.sub(r'<Picture\s+\d+>\s*', '', text)).strip()


def _articulation_sentence(original, speaker):
    take = _section(original, 'TAKE PROMPT')
    paragraph = next((item for item in re.split(r'\n\s*\n', take)
                      if re.search(r'\balone speaks\b|\balone articulates\b', item, re.I)), '')
    if not paragraph:
        return ''
    return (f'Only {speaker} articulates during A1, even where the mouth is not '
            'demonstrably visible; all other characters remain silent.')


def _cuts_text(speech, shots, fps):
    cuts = []
    for shot in shots[1:]:
        when = (Decimal(shot.frame_indices[0]) / fps
                if shot.frame_indices and fps > 0 else shot.start_s)
        if speech.start_s < when < speech.end_s:
            cuts.append(when)
    if not cuts:
        return ''
    if len(cuts) == 1:
        return f'The continuous event crosses only the cut at {_time(cuts[0])} s.'
    return ('The continuous event crosses the cuts at '
            + _join([f'{_time(value)} s' for value in cuts]) + '.')


def _anchor_title(realizer, support_id=None):
    support_ids = list(realizer._primary_support_ids())
    chosen = support_id or (support_ids[0] if support_ids else None)
    if not chosen:
        return 'STRUCTURAL ANCHORS', None
    word = re.split(r'[\s\-]+', realizer.name(chosen).strip().strip('. '))[-1]
    return (word.upper() if word else 'STRUCTURAL ANCHORS'), chosen


_OPPOSITE = {'north': 'south', 'south': 'north', 'east': 'west', 'west': 'east'}
_SCREEN_DIRECTION = {'screen-left': 'toward screen-left', 'screen-right': 'toward screen-right',
                     'toward camera': 'toward the camera', 'away from camera': 'away from the camera'}


class _FootprintBox:
    """Read-only adapter from a fact entity record to the shared footprint helpers."""

    def __init__(self, entity):
        yaw = math.radians(float(entity.yaw_deg or 0))
        self.center = (float(entity.x_m), float(entity.y_m or 0), float(entity.z_m))
        self.half = (float(entity.width_m) / 2, float((entity.height_m or 0)) / 2,
                     float(entity.depth_m) / 2)
        self.right = (math.cos(yaw), 0.0, -math.sin(yaw))
        self.forward = (math.sin(yaw), 0.0, math.cos(yaw))


def _box_record(entity):
    if entity is None or any(getattr(entity, field) is None
                             for field in ('x_m', 'z_m', 'width_m', 'depth_m')):
        return None
    return _FootprintBox(entity)


def _cardinal(vector):
    values = list(vector)
    dx, dz = float(values[0]), float(values[-1])
    if abs(dx) >= abs(dz):
        return 'east' if dx >= 0 else 'west'
    return 'south' if dz >= 0 else 'north'


def _cardinal_aligned(vector):
    values = list(vector)
    dx, dz = abs(float(values[0])), abs(float(values[-1]))
    if max(dx, dz) <= 1e-9:
        return None
    return _cardinal(values) if max(dx, dz) / math.hypot(dx, dz) >= 0.92 else None


def _compass(first, second):
    ns = 'north' if 'north' in (first, second) else 'south'
    ew = 'east' if 'east' in (first, second) else 'west'
    return ns + ew


def _camera_anchor_placement(point, box, label):
    """Camera placement relative to the primary composition object's footprint."""
    axes = footprint_axes(box)
    station = local_station(point, box)
    side = footprint_side(point, box)
    if axes is None or station is None or side is None:
        return ''
    along, lateral = station
    nearest = nearest_footprint_point(point, box)
    distance = math.hypot(point[0] - nearest[0], point[2] - nearest[1])
    long_dir = _cardinal_aligned(axes['long_axis'])
    short_dir = _cardinal_aligned(axes['short_axis'])
    long_side = (long_dir if along > 0 else _OPPOSITE[long_dir]) if long_dir else None
    lateral_side = (short_dir if lateral > 0 else _OPPOSITE[short_dir]) if short_dir else None
    pieces = []
    if side == 'inside_footprint':
        pieces.append('over its footprint')
    elif side == 'diagonal_corner_sector':
        pieces.append(f"in its {_compass(long_side, lateral_side)} corner sector"
                      if long_side and lateral_side else 'in a corner sector of its footprint')
    elif side.startswith('long_side'):
        pieces.append(f'on its {lateral_side} long side' if lateral_side
                      else 'on one of its long sides')
    elif side.startswith('short_end'):
        pieces.append(f'off its {long_side} short end' if long_side
                      else 'off one of its short ends')
    if long_side and abs(along) >= axes['half_length'] * 0.5:
        qualifier = 'beyond' if abs(along) > axes['half_length'] * 2 else 'near'
        pieces.append(f'{qualifier} its {long_side} end')
    text = f'{_m(distance)} from the {label} footprint'
    return text + (', ' + ', '.join(pieces) if pieces else '')


def _camera_support_sides(point, box):
    axes = footprint_axes(box)
    station = local_station(point, box)
    if axes is None or station is None:
        return None
    along, lateral = station
    long_dir = _cardinal_aligned(axes['long_axis'])
    short_dir = _cardinal_aligned(axes['short_axis'])
    if long_dir is None or short_dir is None:
        return None
    return {'lateral': short_dir if lateral > 0 else _OPPOSITE[short_dir],
            'along': long_dir if along > 0 else _OPPOSITE[long_dir]}


def _station_side_phrase(station_side, camera_sides, label):
    if not station_side or not camera_sides:
        return ''
    if station_side == camera_sides['lateral']:
        return f"on the camera's side of the {label}"
    if station_side == _OPPOSITE[camera_sides['lateral']]:
        return f"on the far side of the {label} from the camera"
    if station_side == camera_sides['along']:
        return f"on the camera's end of the {label}"
    if station_side == _OPPOSITE[camera_sides['along']]:
        return f"at the opposite end of the {label} from the camera"
    return ''


def _nearest_equipment(registry, entities, identity, realizer):
    relation = next((fact for fact in registry.facts
                     if fact.subject_id == identity and fact.predicate == Predicate.RELATIVE_POSITION
                     and fact.typed_value().relation == 'nearest_object'
                     and fact.typed_value().parent_id), None)
    if relation is None:
        return None
    parent = relation.typed_value().parent_id
    if parent not in entities:
        return None
    gap = next((fact.typed_value().distance_m for fact in registry.facts
                if fact.subject_id == identity and fact.predicate == Predicate.DISTANCE
                and fact.object_id == parent
                and fact.typed_value().measurement == 'nearest_object_gap'), None)
    return re.sub(r'\s+', ' ', realizer.the(parent)), gap


def _occlusion_phrase(registry, entities, identity, shot_id, support_id, support_label):
    fact = next((item for item in registry.facts
                 if item.subject_id == identity and item.predicate == Predicate.OCCLUSION
                 and item.shot_id == shot_id), None)
    if fact is None or fact.typed_value().relation != 'partly_occluded':
        return ''
    ids = fact.typed_value().occluder_ids or ()
    names = [entities[item].label for item in ids if item in entities]
    if support_id in ids:
        return (f'partly hidden by {support_label}, which lies between the camera and the '
                'character along the camera line; this is a camera-line relation, not a world '
                'front/behind claim')
    return f'partly hidden by {_join(names)} (camera-line occlusion)' if names else ''


def _camera_axis_tilt(camera_value, support_box, support_label, axis_word):
    values = (camera_value.target_x_m, camera_value.target_z_m,
              camera_value.x_m, camera_value.z_m)
    if any(value is None for value in values):
        return ''
    forward = unit_xz((float(camera_value.target_x_m) - float(camera_value.x_m), 0.0,
                       float(camera_value.target_z_m) - float(camera_value.z_m)))
    axes = footprint_axes(support_box)
    if forward is None or axes is None:
        return ''
    relation, angle = axis_relation((forward[0], forward[1]), axes['long_axis'])
    if angle is None:
        return ''
    axis = f'physical {axis_word} long axis' if axis_word else 'physical long axis'
    return (f"The camera's optical axis meets the {support_label}'s {axis} at about "
            f'{angle:.0f}°; this is a viewing angle, not a tilt of the object.')


def _direction_text(value):
    if not value:
        return 'in an unspecified direction'
    match = re.match(r'world\s*\(\s*([-\d.]+)\s*X,\s*([-\d.]+)\s*Z\s*\)', str(value), re.I)
    if not match:
        simple = re.fullmatch(r'world\s*([+-])\s*([XZ])', str(value).strip(), re.I)
        if simple:
            sign, axis = simple.group(1), simple.group(2).upper()
            if axis == 'X':
                return 'east' if sign == '+' else 'west'
            return 'south' if sign == '+' else 'north'
        return str(value)
    dx, dz = float(match.group(1)), float(match.group(2))
    if abs(dx) < 1e-3:
        return 'south' if dz > 0 else 'north'
    if abs(dz) < 1e-3:
        return 'east' if dx > 0 else 'west'
    base = 'south' if dz > 0 else 'north'
    angle = math.degrees(math.atan2(dx, abs(dz)))
    return f'about {abs(angle):.0f}° {"east" if angle > 0 else "west"} of {base}'


def _camera_inclination(camera_value):
    values = (camera_value.target_x_m, camera_value.target_y_m, camera_value.target_z_m,
              camera_value.x_m, camera_value.y_m, camera_value.z_m)
    if any(value is None for value in values):
        return ''
    horizontal = math.hypot(float(camera_value.target_x_m) - float(camera_value.x_m),
                            float(camera_value.target_z_m) - float(camera_value.z_m))
    if horizontal <= 1e-9:
        return ''
    angle = math.degrees(math.atan2(float(camera_value.target_y_m) - float(camera_value.y_m),
                                    horizontal))
    if abs(angle) < 0.5:
        return 'level'
    return f'{abs(angle):.0f}° {"downward" if angle < 0 else "upward"}'


def _camera_text(camera_value, support_id, support_label, support_box, support_axis,
                 entities, realizer):
    parts = []
    scene_type = realizer.registry.scene_type
    height_reference = ('in world coordinates (Y)' if scene_type == 'SPACE' else
                        'relative to surface Y=0' if scene_type == 'SURFACE' else 'above the floor')
    coordinates = (camera_value.x_m, camera_value.y_m, camera_value.z_m)
    point = (None if any(value is None for value in coordinates)
             else (float(coordinates[0]), float(coordinates[1]), float(coordinates[2])))
    used_fallback = None
    if support_box is not None and point is not None:
        placement = _camera_anchor_placement(point, support_box, support_label)
        parts.append(f'The camera stands {_m(camera_value.y_m)} {height_reference}'
                     + (f', {placement}' if placement else '') + '.')
    elif point is not None and camera_value.anchor_id in entities:
        fallback_box = _box_record(entities[camera_value.anchor_id])
        placement = (_camera_anchor_placement(point, fallback_box,
                                              realizer.name(camera_value.anchor_id))
                     if fallback_box is not None else '')
        used_fallback = camera_value.anchor_id if placement else None
        parts.append(f'The camera stands {_m(camera_value.y_m)} {height_reference}'
                     + (f', {placement}' if placement else '') + '.')
    else:
        parts.append(f'The camera stands {_m(camera_value.y_m)} {height_reference}.')
    inclination = _camera_inclination(camera_value)
    parts.append(f"Its optical axis points {_direction_text(camera_value.direction_world)}"
                 + (f' and is inclined about {inclination}.' if inclination and inclination != 'level'
                    else (', level with the floor.' if scene_type == 'INTERIOR' else ', level with the horizontal plane.') if inclination == 'level' else '.'))
    parts.append('Vertical field of view '
                 + (f'{float(camera_value.fov_y_deg):g}°'
                    if camera_value.fov_y_deg is not None else 'not recorded') + '.')
    if support_box is not None:
        tilt = _camera_axis_tilt(camera_value, support_box, support_label, support_axis)
        if tilt:
            parts.append(tilt)
    if (camera_value.anchor_id and camera_value.anchor_id != support_id
            and camera_value.anchor_id != used_fallback
            and camera_value.anchor_id in entities and camera_value.anchor_distance_m is not None):
        parts.append(f'Nearest visible anchor: {realizer.the(camera_value.anchor_id)}, '
                     f'{_m(camera_value.anchor_distance_m)} from it.')
    if camera_value.subject_id and camera_value.subject_id in entities:
        subject = entities[camera_value.subject_id]
        side = f" from their {camera_value.subject_side} side" if camera_value.subject_side else ''
        parts.append(f'The shot frames {subject.label}{side}.')
        if camera_value.eye_distance_m is not None:
            detail = f'about {_m(camera_value.eye_distance_m)} from the subject\'s eye'
            if camera_value.eye_offset_m is not None:
                offset = camera_value.eye_offset_m
                detail += (f', {_m(abs(offset))} '
                           f'{"below" if float(offset) < 0 else "above"} the eye')
            parts.append(f'Camera-to-eye distance: {detail}.')
    return parts


def _room_extent_text(registry, realizer, support_id, support_box, support_label):
    if support_box is None:
        return ''
    directions = (('north', (0.0, 0.0, -1.0)), ('south', (0.0, 0.0, 1.0)),
                  ('east', (1.0, 0.0, 0.0)), ('west', (-1.0, 0.0, 0.0)))
    hits = {}
    for name, direction in directions:
        best = None
        for entity in registry.entities:
            if entity.kind not in ('wall', 'opening', 'placeholder'):
                continue
            box = _box_record(entity)
            if box is None:
                continue
            distance = ray_distance(support_box.center, direction, box)
            if distance is None:
                continue
            if best is None or distance < best[0]:
                best = (distance, entity)
        if best is not None:
            hits[name] = best
    if len(hits) < 4:
        missing = [name for name, _ in directions if name not in hits]
        return ('The primary room is not enclosed to the ' + _join(missing) +
                ' in the mapped data, so only the full spatial-map extent is stated; '
                'the two extents are not interchangeable.')
    width = hits['east'][0] + hits['west'][0]
    depth = hits['north'][0] + hits['south'][0]
    boundary = '; '.join(
        f'{name}: {_the(realizer.name(hits[name][1].source_id))} at {_w(hits[name][0])}'
        + (' (an opening, not a wall)' if hits[name][1].kind in ('opening', 'placeholder') else '')
        for name, _ in directions)
    return (f'The primary room around {_the(support_label)} is bounded as follows: {boundary}. '
            f'Its clear extent along these cardinal axes is about {_w(width)} east–west by '
            f'{_w(depth)} north–south. This is the room extent, not the full spatial-map extent '
            'stated above.')


def _screen_layout_text(shot_facts, entities, realizer, support_id, registry):
    def label(subject_id):
        return re.sub(r'\s+', ' ', realizer.the(subject_id))
    bounds = {}
    for fact in shot_facts:
        if fact.predicate == Predicate.SCREEN_BOUNDS:
            value = fact.typed_value()
            if any(item is None for item in (value.x_min, value.x_max, value.y_min,
                                             value.y_max, value.region_horizontal)):
                continue
            bounds.setdefault(fact.subject_id, value)
    groups = {'left': [], 'centre': [], 'right': []}
    for subject_id, value in sorted(bounds.items(), key=lambda item: (item[1].x_min, item[0])):
        entity = entities.get(subject_id)
        if entity is None or entity.kind == 'wall' or entity.is_character:
            continue
        if value.region_horizontal in groups:
            groups[value.region_horizontal].append(label(subject_id))
    parts = []
    for region, region_label in (('left', 'screen-left region'), ('centre', 'screen-centre'),
                                 ('right', 'screen-right region')):
        if groups[region]:
            parts.append(f'{region_label}: ' + _join(groups[region]))
    text = ('Screen layout — ' + '; '.join(parts) + '.') if parts else ''
    if not support_id:
        return text
    supported = {fact.subject_id for fact in registry.facts
                 if fact.predicate == Predicate.SUPPORT
                 and fact.typed_value().parent_id == support_id}
    supported |= {fact.subject_id for fact in registry.facts
                  if fact.predicate == Predicate.CONTAINMENT
                  and fact.typed_value().parent_id in supported}
    children = sorted(((subject_id, bounds[subject_id]) for subject_id in supported
                       if subject_id in bounds and subject_id in entities),
                      key=lambda item: (item[1].x_min, item[0]))
    relations = []
    for (first_id, first), (second_id, second) in zip(children, children[1:]):
        first_label, second_label = label(first_id), label(second_id)
        if first.x_max <= second.x_min:
            relations.append(f'{first_label} is screen-left of {second_label}')
        elif second.x_max <= first.x_min:
            relations.append(f'{second_label} is screen-left of {first_label}')
        else:
            relations.append(f'{first_label} and {second_label} overlap on screen; no '
                             'left-to-right order is asserted between them')
    for index, (subject_id, value) in enumerate(children):
        left = next((item for item in children[:index] if item[1].x_max <= value.x_min), None)
        right = next((item for item in children[index + 1:] if item[1].x_min >= value.x_max), None)
        if left and right:
            relations.append(f'{label(subject_id)} lies between '
                             f'{label(left[0])} on screen-left and '
                             f'{label(right[0])} on screen-right')
    if relations:
        joined = '; '.join(item[0].lower() + item[1:] for item in relations)
        text += ' ' + joined[0].upper() + joined[1:] + '.'
    return text


def _range(shot, fps):
    frames = shot.frame_indices
    if not frames or fps <= 0:
        return shot.start_s, shot.end_s
    return Decimal(frames[0]) / fps, Decimal(frames[-1] + 1) / fps


def _raster_changes(view, states, labels, fps, character_ids=None):
    if not view or not states:
        return []
    previous = None
    previous_frame = None
    changes = []
    for frame in view.get('frames') or ():
        current = states.get(pose_key(frame))
        if current is None:
            previous = None
            previous_frame = None
            continue
        if previous is not None:
            for key in sorted(set(previous) | set(current)):
                before, after = previous.get(key) or {}, current.get(key) or {}
                # Only ID-buffer or explicitly depth-tested proxy visibility is asserted.
                def category(value):
                    if value.get('raster_visible'):
                        return 'visible'
                    if value.get('camera_visible'):
                        return 'approximately visible (depth-tested proxy)'
                    if value.get('status') in ('outside', 'behind', 'fully_occluded'):
                        return value['status'].replace('_', ' ')
                    return 'unresolved'
                a, b = category(before), category(after)
                if a != b and (a.startswith(('visible', 'approximately visible')) or
                               b.startswith(('visible', 'approximately visible'))):
                    name = labels.get(key, key)
                    camera_changed = any(frame.get(field) != previous_frame.get(field) for field in ('position', 'target', 'fov_y_deg'))
                    old_entities = {e.key: (e.center, e.forward) for e in previous_frame.get('scene_entities') or ()}
                    new_entities = {e.key: (e.center, e.forward) for e in frame.get('scene_entities') or ()}
                    entity_changed = key in old_entities and key in new_entities and old_entities[key] != new_entities[key]
                    other_changed = any(old_entities[k] != new_entities[k] for k in old_entities.keys() & new_entities.keys() if k != key)
                    cause = ('camera and scene motion' if camera_changed and (entity_changed or other_changed) else
                             'camera motion' if camera_changed else 'entity motion' if entity_changed else
                             'other scene motion' if other_changed else
                             'cause unresolved')
                    changes.append(f'{name}: {a} → {b} at {_time(Decimal(frame["frame_index"]) / fps)} s (rendered frame; {cause}).')
        previous = current
        previous_frame = frame
    frames = view.get('frames') or ()
    if len(frames) > 1:
        first, last = states.get(pose_key(frames[0])) or {}, states.get(pose_key(frames[-1])) or {}
        for key in sorted(first.keys() & last.keys()):
            if character_ids is not None and key not in character_ids:
                continue
            a, b = first[key], last[key]
            if not (a.get('raster_visible') and b.get('raster_visible') and a.get('bounds') and b.get('bounds')):
                continue
            before = a['bounds'][3] - a['bounds'][1]
            after = b['bounds'][3] - b['bounds'][1]
            if abs(after - before) >= .05:
                note = ''
                if after < .10 and b.get('raster_visible'):
                    note = (f' {labels.get(key, key)} remains partly inside the frame at the last '
                            'rendered frame, so no exit is asserted.')
                changes.append(f'{labels.get(key, key)} visible height changes from {before * 100:.0f}% to {after * 100:.0f}% between the first and last rendered frame; this is screen coverage, not physical size.' + note)
    return changes


def _vector_text(values):
    return ', '.join(f'{float(value):.3f}' for value in values)


def _camera_keyframe_lines(analysis, shots, fps):
    """Resolved camera keyframes from the existing rendered edit, not the author text."""
    if not analysis:
        return ()
    from .compiler import rendered_edit
    edit = rendered_edit(analysis)
    records = {item['shot_id']: item for item in edit.get('shots', ())}
    lines = ['[CAMERA KEYFRAMES]',
             'Camera states after Smart Camera correction. A static shot states one pose for '
             'the whole interval; a moving shot states its resolved keyframes and times. '
             'Interpolation between keyframes is the rendered edit, never a new estimate. '
             'A keyframe time is the resolved trajectory control time and may lie just outside '
             'the rendered shot interval at a cut.']
    for index, shot in enumerate(shots):
        start, end = _range(shot, fps)
        record = records.get(shot.shot_id) or {}
        keys = [key for key in (record.get('keyframes') or ())
                if key.get('position_m') is not None and key.get('look_at_m') is not None]
        header = f'SHOT {index + 1:02d} | {_time(start)}–{_time(end)} s | '
        if record.get('status') != 'rendered':
            lines.append(header + 'not rendered; no resolved camera state.')
            continue
        if not keys:
            lines.append(header + 'no resolved camera keyframe is recorded.')
            continue
        first = keys[0]
        static = all(tuple(key['position_m']) == tuple(first['position_m'])
                     and tuple(key['look_at_m']) == tuple(first['look_at_m'])
                     and key.get('fov_y_deg') == first.get('fov_y_deg') for key in keys)
        first_fov = (f'{float(first["fov_y_deg"]):g}°' if first.get('fov_y_deg') is not None
                     else 'not recorded')
        if static:
            lines.append(header + 'static camera | position '
                         + _vector_text(first['position_m']) + ' m | look-at '
                         + _vector_text(first['look_at_m']) + ' m | vertical FOV ' + first_fov)
            continue
        lines.append(header + f'moving camera | {len(keys)} resolved keyframes')
        for key in keys:
            fov = (f'{float(key["fov_y_deg"]):g}°' if key.get('fov_y_deg') is not None
                   else 'not recorded')
            lines.append(f'  {_time(Decimal(key["time_s"]))} s | position '
                         + _vector_text(key['position_m']) + ' m | look-at '
                         + _vector_text(key['look_at_m']) + ' m | vertical FOV ' + fov)
    projection = edit.get('projection') or {}
    parts = []
    if projection.get('fov_limit_deg') is not None:
        parts.append(f'vertical FOV cap {float(projection["fov_limit_deg"]):g}°')
    if projection.get('fov_tangent_scale') is not None:
        parts.append(f'tangent scale {float(projection["fov_tangent_scale"]):g}')
    if projection.get('barrel_distortion') is not None:
        parts.append(f'barrel distortion {float(projection["barrel_distortion"]):g}')
    if parts:
        lines.append('PROJECTION | ' + '; '.join(parts)
                     + '; applied by the renderer to every shot.')
    lines.append('[/CAMERA KEYFRAMES]')
    return tuple(lines)


def _context_video_bindings(reference_bindings, video):
    """State the verified video reference, never a hard-coded Video 1 claim."""
    lines = []
    for line in reference_bindings:
        if line == 'Video 1: resolved camera, framing, blocking and shot continuity.':
            if video.get('number'):
                lines.append(f'<Video {video["number"]}>: resolved camera, framing, blocking and '
                             'shot continuity from the assigned reference.')
            else:
                lines.append('Video reference: unassigned; no video reference number is supplied. '
                             'Camera, framing, blocking and shot continuity below are resolved '
                             'geometry, not a connection claim.')
            continue
        lines.append(line)
    return tuple(lines)


@dataclass
class PreparedScene:
    """Everything ``serialize`` resolves once, shared by every renderer.

    The V4 blocks and the RCS v2.1 Context-IR read the same prepared values, so a fact
    is resolved once and never re-derived from prose. ``diagnostics`` is mutable on
    purpose: a renderer may add the limits it discovered while formatting.
    """

    registry: object
    diagnostics: list
    plan: object
    realizer: object
    moving_ids: frozenset
    initial_station: object
    entities: dict
    characters: tuple
    pictures: tuple
    numbers: dict
    support_ids: tuple
    support_id: str | None
    support_entity: object
    support_box: object
    support_label: str
    support_axis: str | None
    scene: str
    environment: str
    events: tuple
    addressee: int | None
    gestures: tuple
    sound: tuple
    directions: tuple
    speech_addressees: dict
    appearances: dict
    video: dict
    audio: dict
    fps: object
    title: str
    storyboard_text: str
    original_take: str
    registry_snapshot: dict


def _assert_same_source(snapshot, registry):
    """Prove that the card's relabeled registry still describes the same take.

    The RCS header declares the snapshot digest while its own sections read the relabeled
    copy. Entity labels and re-resolved speech may differ; the facts, the shots and the
    geometry of every entity may not.
    """
    from .semantic_v2.facts import registry_to_json
    actual = registry_to_json(registry)
    entity_ids = [str(item.get('source_id')) for item in snapshot.get('entities') or ()]
    fact_ids = [str(item.get('fact_id')) for item in snapshot.get('facts') or ()]
    shot_ids = [str(item.get('shot_id')) for item in snapshot.get('shots') or ()]
    for name, declared, current in (
            ('entities', entity_ids, [entity.source_id for entity in registry.entities]),
            ('facts', fact_ids, [fact.fact_id for fact in registry.facts]),
            ('shots', shot_ids, [shot.shot_id for shot in registry.shots])):
        if declared != current:
            raise ValueError(f'REGISTRY_MISMATCH: the canonical snapshot and the RCS registry '
                             f'disagree on {name}; refusing to declare a digest for a different '
                             'registry')

    def geometry(entity):
        return tuple(entity.get(key) for key in
                     ('source_id', 'kind', 'present', 'x_m', 'y_m', 'z_m', 'width_m', 'depth_m',
                      'height_m', 'yaw_deg', 'shape'))

    if [geometry(item) for item in snapshot.get('entities') or ()] != \
            [geometry(item) for item in actual['entities']]:
        raise ValueError('REGISTRY_MISMATCH: the canonical snapshot and the RCS registry '
                         'disagree on entity geometry')
    if (snapshot.get('facts') or []) != actual['facts']:
        raise ValueError('REGISTRY_MISMATCH: the canonical snapshot and the RCS registry '
                         'disagree on resolved facts')
    if (snapshot.get('shots') or []) != actual['shots']:
        raise ValueError('REGISTRY_MISMATCH: the canonical snapshot and the RCS registry '
                         'disagree on shot records')


def _prepare(registry, *, original_take='', reference_metadata='', storyboard_text='',
             registry_snapshot=None):
    """Resolve the shared scene card inputs once, before any section is written."""
    from .semantic_v2.registry_digest import registry_snapshot as _snapshot
    # One canonical snapshot of the source registry, taken before the card relabels names or
    # re-resolves speech. That exact payload is what SPATIAL_FACTS_JSON carries and what the
    # RCS header must declare.
    if registry_snapshot is None:
        registry_snapshot = _snapshot(registry)
    metadata, diagnostics = _metadata(reference_metadata)
    storyboard_text = storyboard_text or registry.author_text or ''
    speech, speech_complete, speech_unresolved, speech_data = _rcs_speech(registry, storyboard_text)
    registry = replace(registry, speech=speech, speech_complete=speech_complete,
                       speech_unresolved=speech_unresolved)
    registry, name_diagnostics = _english_entities(registry)
    diagnostics.extend(name_diagnostics)
    _assert_same_source(registry_snapshot, registry)
    ids = [e.source_id for e in registry.entities]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate entity IDs make reference bindings ambiguous')
    shot_ids = [s.shot_id for s in registry.shots]
    if len(shot_ids) != len(set(shot_ids)):
        raise ValueError('duplicate shot IDs make frame scopes ambiguous')
    plan = plan_facts(registry)
    validation = validate(plan)
    if validation.errors:
        raise ValueError('invalid resolved facts: ' + '; '.join(validation.errors))
    diagnostics.extend(item for item in validation.warnings
                       if not item.startswith('structured speech block is incomplete:'))
    realizer = Realizer(plan)
    realizer._occluder_names = lambda ids: [realizer.name(item) for item in ids if item in realizer.entities] or ['foreground geometry']
    moving_ids = frozenset(f.subject_id for f in registry.facts if f.predicate == Predicate.CHARACTER_MOVE)
    initial_station = realizer._station_phrase
    realizer._station_phrase = lambda identity: None if identity in moving_ids else initial_station(identity)
    entities = registry.entity_map()
    characters = tuple(sorted(registry.characters(),
                              key=lambda e: (e.picture is None, e.picture or 0, e.source_id)))
    pictures = [e.picture for e in characters if e.picture is not None]
    if len(pictures) != len(set(pictures)):
        diagnostics.append('A Picture is assigned to multiple characters; verify the reference bindings.')
    numbers = {e.source_id: i + 1 for i, e in enumerate(characters)}
    realizer.subject_numbers = lambda: numbers
    support_ids = tuple(realizer._primary_support_ids())
    support_id = (max(support_ids, key=lambda key: (
        sum(1 for fact in registry.facts
            if fact.predicate == Predicate.RELATIVE_POSITION
            and fact.typed_value().relation == 'station'
            and fact.typed_value().parent_id == key),
        -support_ids.index(key))) if support_ids else None)
    support_entity = entities.get(support_id) if support_id else None
    support_box = _box_record(support_entity)
    support_label = realizer.name(support_id) if support_id else ''
    support_orientation = next((fact for fact in registry.facts
                                if fact.subject_id == support_id and
                                fact.predicate == Predicate.ORIENTATION), None)
    support_direction = (support_orientation.typed_value().body_direction
                         if support_orientation is not None else None)
    support_axis = None
    if support_box is not None:
        support_axes = footprint_axes(support_box)
        support_long = (_cardinal_aligned(support_axes['long_axis'])
                        if support_axes is not None else None)
        support_axis = {'east': 'east–west', 'west': 'east–west',
                        'north': 'north–south', 'south': 'north–south'}.get(support_long)
    if support_axis is None:
        support_axis = {'east': 'east–west', 'west': 'east–west',
                        'north': 'north–south', 'south': 'north–south'}.get(support_direction)
    scene, environment, events, addressee, gestures, sound = _author(registry, original_take)
    if not original_take:
        events = []
        addressee = None
        gestures, sound = [], []
        diagnostics.append('Original take was not supplied; authored performance may be incomplete.')
    directions, direction_diagnostics = _storyboard_directions(storyboard_text, events, characters)
    for direction in directions:
        if direction.actor_id and re.search(r'\bturn(?:s|ing)?\b[^.]{0,40}\bhead\b', direction.text, re.I):
            actor = next(c for c in characters if c.source_id == direction.actor_id)
            if any(not (direction.start <= when < direction.end) and re.search(
                    r'\b' + re.escape(actor.label) + r'\b[^.]{0,100}\bturns?\b[^.]{0,40}\bhead\b', body, re.I)
                   for when, body in events):
                direction_diagnostics.append(f'Storyboard shot {direction.shot}: {actor.label} head action differs in timing from the original take; both sources retained.')
    diagnostics.extend(direction_diagnostics)
    speech_addressees = _speech_addressees(speech_data, characters)
    appearance_registry = registry
    if original_take:
        appearance_registry = replace(registry, author_text=original_take)
    appearances = likeness(appearance_registry)
    if not environment:
        diagnostics.append('Authored environment description is unavailable.')
    video = metadata.get('video') if isinstance(metadata.get('video'), dict) else {}
    audio = metadata.get('audio') if isinstance(metadata.get('audio'), dict) else {}
    for label, item in (('video', video), ('audio', audio)):
        if item.get('number') is not None and (type(item['number']) is not int or item['number'] <= 0):
            diagnostics.append(f'{label} reference number must be a positive integer.')
            item = {}
            if label == 'video':
                video = item
            else:
                audio = item
    if not video.get('number'):
        diagnostics.append('Video reference assignment is not supplied.')
    if registry.speech and not audio.get('number'):
        diagnostics.append('Audio reference assignment is not supplied.')
    if audio.get('speaker_id'):
        speaker_id = next((entity.source_id for entity in characters
                           if entity.source_id == audio['speaker_id'] or
                           entity.label.casefold() == str(audio['speaker_id']).casefold()), None)
        if speaker_id:
            audio = {**audio, 'speaker_id': speaker_id}
    if not registry.speech_complete:
        diagnostics.append('Structured speech is incomplete: ' + '; '.join(registry.speech_unresolved))
    fps = registry.fps
    if fps <= 0:
        diagnostics.append('FPS is missing or invalid; authored shot times are retained.')
    title = _take_name(scene, metadata)
    return PreparedScene(
        registry=registry, diagnostics=diagnostics, plan=plan, realizer=realizer,
        moving_ids=moving_ids, initial_station=initial_station, entities=entities,
        characters=characters, pictures=tuple(pictures), numbers=numbers,
        support_ids=support_ids, support_id=support_id, support_entity=support_entity,
        support_box=support_box, support_label=support_label, support_axis=support_axis,
        scene=scene, environment=environment, events=tuple(events), addressee=addressee,
        gestures=tuple(gestures), sound=tuple(sound), directions=tuple(directions),
        speech_addressees=speech_addressees, appearances=appearances, video=video,
        audio=audio, fps=fps, title=title, storyboard_text=storyboard_text,
        original_take=original_take or '', registry_snapshot=registry_snapshot)


def _serialize_v20(prep, *, analysis=None, compact=None, spatial_context=None):
    """The v2.0 readable card plus the full V4 reconstruction layer.

    Kept as the regression reference the v2.1 compact export is measured against; the
    node no longer serves it. Its text is byte-identical to the published v2.0 output.
    """
    registry = prep.registry
    diagnostics = prep.diagnostics
    realizer = prep.realizer
    entities = prep.entities
    characters = prep.characters
    numbers = prep.numbers
    moving_ids = prep.moving_ids
    initial_station = prep.initial_station
    support_id, support_box, support_label = prep.support_id, prep.support_box, prep.support_label
    support_axis = prep.support_axis
    scene, environment = prep.scene, prep.environment
    events, addressee, gestures, sound = prep.events, prep.addressee, prep.gestures, prep.sound
    directions = prep.directions
    speech_addressees, appearances = prep.speech_addressees, prep.appearances
    video, audio, fps, title = prep.video, prep.audio, prep.fps, prep.title
    pictures = list(prep.pictures)
    lines = ['RESOLVED CINEMATIC SCENE v2.0',
             f'Take: {title} / {_time(registry.duration_s)} s / {registry.aspect} / {_fps_text(fps)} fps',
             _task_line(video, bool(audio.get('number')), bool(prep.original_take)),
             '', '[IDENTITY]']
    trace = []
    for entity in characters:
        picture = f'<Picture {entity.picture}>' if entity.picture is not None else 'Picture unassigned'
        description = (appearances.get(entity.source_id) or {}).get('description') or 'Appearance not supplied.'
        ref = next((f for f in registry.facts if f.subject_id == entity.source_id and f.predicate == Predicate.REFERENCE), None)
        proxy = ref.typed_value().proxy_color if ref else None
        if proxy and video.get('number'):
            description = f'{proxy} mannequin in <Video {video["number"]}>. {description}'
        elif proxy:
            description = (f'{proxy} proxy in the structural preview (identity only; '
                           'no video reference assigned). ' + description)
        elif description and not description.rstrip().endswith('.'):
            description += '.'
        lines.append(f'{entity.label} | {picture} | <Subject {numbers[entity.source_id]}> | {description}')
        if entity.picture is None or entity.source_id not in appearances:
            diagnostics.append(f'{entity.label}: missing picture binding or authored appearance.')
        trace.append(('identity:' + entity.source_id, tuple(f.fact_id for f in registry.facts if f.subject_id == entity.source_id and f.predicate in (Predicate.IDENTITY, Predicate.REFERENCE))))
    environment_pictures = sorted({int(item) for item in re.findall(r'<Picture\s+(\d+)>', scene)} - set(pictures))
    if environment_pictures:
        lines.append(_environment_identity(scene, environment_pictures, title, len(characters) + 1))
        trace.append(('identity:environment', ('original_take:SCENE LOCK',)))
    if video.get('number'):
        role = video.get('role') if isinstance(video.get('role'), str) and video['role'].strip() else (
            'Structure reference only: retain the actual camera, cuts, body orientation, blocking, '
            'screen positions, relative scale, framing and represented occlusions. Replace the proxy '
            'appearance with the assigned Pictures. Mannequin colours and box shapes are not real '
            'materials, costumes or character features. The character identities remain distinct '
            'throughout.')
        if registry.scene_type != 'INTERIOR' and not video.get('role'):
            role = ('Structure reference only: retain the camera, cuts, subject positions, orientations, '
                    'relative scale, framing and represented occlusions. Replace proxy appearance '
                    'with the assigned reference appearance.')
        lines.append(f'<Video {video["number"]}> | {role.strip().rstrip(".")}.')
        appearing = {fact.subject_id for fact in registry.facts
                     if fact.predicate == Predicate.VISIBILITY
                     and entities.get(fact.subject_id) is not None
                     and entities[fact.subject_id].is_character
                     and fact.typed_value().category in ('V', 'P')}
        if characters and len(appearing) == len(characters):
            count = realizer._count_word(len(characters))
            lines[-1] += f' All {count} characters appear at least once.'
    if audio.get('number'):
        role = audio.get('role') if isinstance(audio.get('role'), str) and audio['role'].strip() else 'Voice-timbre reference'
        role = role.strip().rstrip('.')
        speakers = [entity for entity in characters
                    if entity.source_id == audio.get('speaker_id') or
                    entity.label.casefold() == str(audio.get('speaker_id') or '').casefold()]
        if len(speakers) == 1 and speakers[0].label not in role:
            voice = f', {audio["voice_id"]}' if audio.get('voice_id') else ''
            role += f' for {speakers[0].label} (<Subject {numbers[speakers[0].source_id]}>{voice})'
        if 'not a reused signal' not in role.casefold():
            role += '; vocal characteristics only, not a reused signal or source of spoken words'
        lines.append(f'<Audio {audio["number"]}> | {role}.')
    lines += ['', '[WORLD]']
    environment_line = environment or 'Authored environment is unavailable.'
    if environment and environment_pictures:
        environment_line += (' The appearance references are not additional camera viewpoints to insert '
                             'into the edit.')
    lines.append('ENVIRONMENT: ' + environment_line)
    if registry.scene_type == 'SURFACE':
        lines.append('SURFACE: world Y=0 m.')
    elif registry.scene_type == 'SPACE':
        lines.append('SPACE: positions use world coordinates.')
    for entity in registry.entities:
        if entity.kind != 'object' or entity.pitch_deg is None or not entity.present:
            continue
        lines.append(f'OBJECT: {entity.label}; centre X {entity.x_m}, Y {entity.y_m}, Z {entity.z_m} m; '
                     f'yaw {entity.yaw_deg}°, pitch {entity.pitch_deg}°, roll {entity.roll_deg}°.')
    trace.append(('ENVIRONMENT', ('original_take:SCENE LOCK',)))
    realizer._world()
    world_fragments = list(realizer.fragments)
    anchor_title, _ = _anchor_title(realizer, support_id)
    architecture, anchors, staging_fragments = [], [], []
    for fragment in world_fragments:
        if fragment.template_id in ('world_extent_v1', 'wall_groups_v1', 'wall_equipment_v1'):
            text = fragment.text
            if fragment.template_id == 'world_extent_v1':
                text = text.replace('The mapped area spans', 'The complete spatial map spans', 1)
                if 'not the size of a single room' not in text:
                    text = (text.rstrip('.') + '. This is the full mapped area, not the size of '
                            'a single room.')
            architecture.append(replace(fragment, text=text))
            trace.append(('ARCHITECTURE', fragment.fact_ids))
        elif fragment.template_id == 'support_group_v1':
            text = fragment.text.replace('and its long axis running',
                                         'and its physical long axis running')
            anchors.append(replace(fragment, text=text))
            trace.append((anchor_title, fragment.fact_ids))
        elif fragment.template_id == 'containment_v1':
            parent = str(fragment.parameters.get('parent', ''))
            if re.search(r'\b(?:chamber|container|case|cabinet|refrigerator|drawer|enclosure|vial|tank)\b',
                         parent, re.I):
                anchors.append(fragment)
                trace.append((anchor_title, fragment.fact_ids))
        elif fragment.template_id in ('character_position_v1', 'character_walls_v1',
                                      'nearest_equipment_v1'):
            continue
        else:
            staging_fragments.append(fragment)
    staging_extra = []
    for entity in characters:
        station = next((f for f in registry.facts if f.subject_id == entity.source_id and f.predicate == Predicate.RELATIVE_POSITION and f.typed_value().relation == 'station'), None)
        if station:
            continue
        orientation = next((f for f in registry.facts if f.subject_id == entity.source_id and f.predicate == Predicate.ORIENTATION), None)
        direction = orientation.typed_value().body_direction if orientation else None
        staging_extra.append((f'{entity.label}: physical station is not established.' +
                              (f' Body faces {direction}.' if direction else ''),
                              (orientation.fact_id,) if orientation else ()))
        trace.append(('STAGING', (orientation.fact_id,) if orientation else ()))
    staging_text = [fragment.text for fragment in staging_fragments if fragment.text]
    staging_text.extend(text for text, _ in staging_extra)
    standing = [entity for entity in characters
                if any(fact.subject_id == entity.source_id and
                       fact.predicate == Predicate.RELATIVE_POSITION and
                       fact.typed_value().relation == 'station'
                       for fact in registry.facts)]
    if characters and len(standing) == len(characters) and not moving_ids:
        staging_text.insert(0, f"{realizer._count_word(len(standing)).capitalize()} fixed "
                               'standing stations throughout.')
    staging_text.extend(_wall_staging_lines(realizer, characters))
    equipment = _nearest_equipment_line(world_fragments)
    if equipment:
        staging_text.append(equipment)
    if not moving_ids and characters:
        staging_text.append('No character walks or changes station during the take.')
    if characters:
        staging_text.append('Body directions are independent of head turns and gaze.')
    lines.append('ARCHITECTURE: ' + (' '.join(fragment.text for fragment in architecture)
                                     if architecture else 'Not established.'))
    room_extent = (_room_extent_text(registry, realizer, support_id, support_box, support_label)
                   if registry.scene_type == 'INTERIOR' else '')
    if room_extent:
        lines[-1] += ' ' + room_extent
    lines.append(anchor_title + ': ' + (' '.join(fragment.text for fragment in anchors)
                                        if anchors else 'Not established.'))
    lines.append('STAGING: At take start: ' + (' '.join(staging_text)
                                               if staging_text else 'Not established.'))
    lines += ['', '[SHOTS]']
    lines += ['Each card describes the resolved composition at the opening frame of the shot, then the actual '
              'changes recorded inside it. Percentages are approximate screen extents from the left/top of the '
              'frame; height is the visible image height, not stature. Approximate (proxy) bounds supply '
              'structural placement only; real shape, material and detailed visibility follow the appearance '
              'references. Overlapping screen ranges do not by themselves establish occlusion.']
    views = {v['shot'].shot_id: v for v in analysis.get('shots', ())} if analysis else {}
    states = (compact or {}).get('states') or {}
    shots = sorted(registry.shots, key=lambda x: x.index)
    for index, shot in enumerate(shots):
        start, end = _range(shot, fps)
        if not shot.frame_indices:
            diagnostics.append(f'{shot.shot_id}: actual frame membership unavailable.')
        elif tuple(shot.frame_indices) != tuple(range(shot.frame_indices[0], shot.frame_indices[-1] + 1)):
            diagnostics.append(f'{shot.shot_id}: frame membership is not contiguous.')
        if index and shot.frame_indices and shots[index - 1].frame_indices and shot.frame_indices[0] != shots[index - 1].frame_indices[-1] + 1:
            diagnostics.append(f'{shot.shot_id}: frame membership does not follow the preceding shot.')
        frame_text = f'frames {shot.frame_indices[0]}–{shot.frame_indices[-1]}' if shot.frame_indices else 'frames unavailable'
        lines += ['', f'SHOT {index + 1:02d} | {_time(start)}–{_time(end)} s | {frame_text}']
        trace.append(('shot:' + shot.shot_id, ('frame_indices', 'fps')))
        realizer.fragments = []
        realizer._camera(shot.shot_id)
        camera_fragments = list(realizer.fragments)
        camera_fact = next((f for f in registry.facts if f.shot_id == shot.shot_id and f.predicate == Predicate.CAMERA), None)
        camera_value = camera_fact.typed_value() if camera_fact else None
        camera_moves = [f for f in registry.facts
                        if f.shot_id == shot.shot_id and f.predicate == Predicate.CAMERA_MOVE]
        if camera_value is not None:
            camera_text = _camera_text(camera_value, support_id, support_label, support_box,
                                       support_axis, entities, realizer)
        else:
            camera_text = [fragment.text for fragment in camera_fragments if fragment.text]
        if not camera_moves and camera_text:
            camera_text.insert(0, 'Static camera throughout this shot.')
        lines.append('CAMERA: ' + (' '.join(camera_text) if camera_text else 'Not established.'))
        for track in registry.object_tracks:
            entity = entities.get(str(track.get('char_id')))
            if entity is None or entity.kind != 'object':
                continue
            keys = [key for key in track.get('keyframes', ())
                    if isinstance(key, dict) and start <= float(key.get('time_s', -1)) <= end]
            for key in keys:
                centre = key.get('center_m') or ()
                if len(centre) != 3:
                    continue
                lines.append(f"OBJECT POSE: {entity.label} at {_time(key['time_s'])} s: "
                             f"centre X {centre[0]}, Y {centre[1]}, Z {centre[2]} m; "
                             f"yaw {key.get('yaw_deg', 0)}°, pitch {key.get('pitch_deg', 0)}°, "
                             f"roll {key.get('roll_deg', 0)}°.")
        trace.extend(('CAMERA:' + shot.shot_id, fragment.fact_ids) for fragment in camera_fragments)
        realizer.fragments = []
        realizer._cast(shot.shot_id)
        cast_fragments = list(realizer.fragments)
        realizer.fragments = []
        realizer._absence(shot.shot_id)
        absence_fragments = list(realizer.fragments)
        realizer.fragments = []
        realizer._screen_order(shot.shot_id)
        order_fragments = list(realizer.fragments)
        realizer.fragments = []
        realizer._background(shot.shot_id)
        background_fragments = list(realizer.fragments)
        realizer.fragments = []
        realizer._composition(shot.shot_id)
        composition = list(realizer.fragments)
        by_label = {entity.label: entity.source_id for entity in registry.entities}
        bounds_by_id = {}
        for fact in registry.facts:
            if (fact.shot_id == shot.shot_id and fact.predicate == Predicate.SCREEN_BOUNDS
                    and fact.subject_id not in bounds_by_id):
                bounds_by_id[fact.subject_id] = fact
        cast_lines = []
        visible_count = 0
        view_by_id = {fact.subject_id: fact.typed_value() for fact in registry.facts
                      if fact.shot_id == shot.shot_id and fact.predicate == Predicate.CAMERA_VIEW}
        station_side_by_id = {}
        for fact in registry.facts:
            if fact.predicate != Predicate.RELATIVE_POSITION:
                continue
            value = fact.typed_value()
            if value.relation == 'station' and value.side_world:
                station_side_by_id.setdefault(fact.subject_id, value.side_world)
        camera_sides = None
        if camera_value is not None and support_box is not None:
            camera_sides = _camera_support_sides(
                (float(camera_value.x_m), float(camera_value.y_m), float(camera_value.z_m)),
                support_box)
        for fragment in cast_fragments:
            for member in fragment.parameters.get('members', ()):
                visible_count += 1
                identity = by_label.get(member['label'])
                fact = bounds_by_id.get(identity)
                side_phrase = (_station_side_phrase(station_side_by_id.get(identity),
                                                    camera_sides, support_label)
                               if support_label else '')
                nearest = (_nearest_equipment(registry, entities, identity, realizer)
                           if identity else None)
                occlusion = (_occlusion_phrase(registry, entities, identity, shot.shot_id,
                                               support_id, support_label)
                             if identity else '')
                cast_lines.append(_cast_line(member, _height_pct(fact) if fact else '?',
                                             view_by_id.get(identity), side_phrase, nearest,
                                             occlusion,
                                             fact.typed_value().region_horizontal if fact else ''))
        absent_groups = {}
        for fragment in absence_fragments:
            for key in ('outside', 'behind', 'hidden', 'unresolved'):
                absent_groups.setdefault(key, []).extend(fragment.parameters.get(key) or ())
        absent_groups['_moving'] = moving_ids
        absent_groups['_station'] = {
            entity.source_id: (None if entity.source_id in moving_ids else initial_station(entity.source_id))
            for entity in characters}
        cast_lines.extend(_absence_lines(absent_groups, entities, numbers))
        confirmed_everywhere = None
        shot_view = views.get(shot.shot_id) or {}
        if states and shot_view.get('frames'):
            character_ids = {entity.source_id for entity in characters}
            per_frame = []
            for frame in shot_view['frames']:
                state = states.get(pose_key(frame)) or {}
                per_frame.append({key for key, value in state.items()
                                  if value.get('raster_visible') and key in character_ids})
            common = set.intersection(*per_frame) if per_frame else set()
            if len(common) == 1:
                only = entities.get(next(iter(common)))
                confirmed_everywhere = only.label if only else None
                if confirmed_everywhere:
                    cast_lines.append(f'Only {confirmed_everywhere} is confirmed visible throughout this '
                                      'shot in the rendered frames.')
        if cast_lines and order_fragments and visible_count > 1:
            lines.append('CAST (screen left to right at opening'
                         + ('; unchanged):' if not moving_ids else '):'))
        elif cast_lines:
            lines.append('CAST (at the opening frame):')
        else:
            lines.append('CAST: Not established.')
        lines.extend(cast_lines)
        trace.extend(('CAST:' + shot.shot_id, fragment.fact_ids)
                     for fragment in cast_fragments + absence_fragments + order_fragments)
        composition_text = [fragment.text for fragment in composition if fragment.text]
        composition_text.extend(fragment.text for fragment in background_fragments if fragment.text)
        covered = {item for fragment in composition for item in fragment.fact_ids}
        extras = []
        for fact in registry.facts:
            entity = entities.get(fact.subject_id)
            if (fact.shot_id != shot.shot_id or fact.predicate != Predicate.SCREEN_BOUNDS or
                    fact.fact_id in covered or entity is None or entity.is_character or entity.kind == 'wall'):
                continue
            value = fact.typed_value()
            extra_quality = ('approximately visible proxy' if value.bounds_type.startswith('approximate')
                             else 'visible')
            extras.append(f'{entity.label} — {extra_quality}, screen width '
                          f'{float(value.x_min)*100:.0f}–{float(value.x_max)*100:.0f}%, height '
                          f'{float(value.y_min)*100:.0f}–{float(value.y_max)*100:.0f}%')
            trace.append(('screen:' + shot.shot_id + ':' + entity.source_id, (fact.fact_id,)))
        if extras:
            composition_text.append('Also confirmed visible: ' + '; '.join(extras) + '.')
        # A screen overlap is only a projection relation.  Centre depths may
        # establish an approximate depth association, never physical occlusion.
        shot_facts = [f for f in registry.facts if f.shot_id == shot.shot_id]
        for transparent in (e for e in registry.entities if 'transparent' in e.label.lower()):
            tb = next((f for f in shot_facts if f.subject_id == transparent.source_id and f.predicate == Predicate.SCREEN_BOUNDS), None)
            td = next((f for f in shot_facts if f.subject_id == transparent.source_id and f.predicate == Predicate.DEPTH), None)
            if not tb or not td:
                continue
            a = tb.typed_value()
            names = []
            for entity in characters:
                cb = next((f for f in shot_facts if f.subject_id == entity.source_id and f.predicate == Predicate.SCREEN_BOUNDS), None)
                cd = next((f for f in shot_facts if f.subject_id == entity.source_id and f.predicate == Predicate.DEPTH), None)
                if not cb or not cd:
                    continue
                b = cb.typed_value()
                if a.x_min < b.x_max and b.x_min < a.x_max and a.y_min < b.y_max and b.y_min < a.y_max and td.typed_value().centre_m < cd.typed_value().centre_m:
                    names.append(entity.label)
                    trace.append(('transparent:' + shot.shot_id + ':' + entity.source_id, (tb.fact_id, td.fact_id, cb.fact_id, cd.fact_id)))
            if names:
                composition_text.append(
                    f"{_join(names)} {'is' if len(names) == 1 else 'are'} seen through the "
                    f"{realizer.name(transparent.source_id)}; this is a transparent region, not an "
                    'opaque occluder, and approximate centre depths and proxy bounds mean that '
                    'overlap alone does not establish opaque occlusion.')
        # The camera side and station side refer to the same resolved anchor.
        if support_id and support_label and camera_sides:
            same, far, station_ids = [], [], []
            for entity in characters:
                if entity.source_id in moving_ids:
                    continue
                phrase = _station_side_phrase(station_side_by_id.get(entity.source_id),
                                              camera_sides, support_label)
                if phrase.startswith("on the camera's side"):
                    same.append(entity.label)
                elif 'far side' in phrase:
                    far.append(entity.label)
                if phrase:
                    station = next((fact for fact in registry.facts
                                    if fact.subject_id == entity.source_id and
                                    fact.predicate == Predicate.RELATIVE_POSITION and
                                    fact.typed_value().relation == 'station' and
                                    fact.typed_value().side_world), None)
                    if station is not None:
                        station_ids.append(station.fact_id)
            if same or far:
                pieces = []
                if same:
                    pieces.append(f"{_join(same)} {'are' if len(same) > 1 else 'is'} on the "
                                  "camera's side")
                if far:
                    pieces.append(f"{_join(far)} {'are' if len(far) > 1 else 'is'} across it on "
                                  'the far side')
                sentence = ('Relative to the camera and ' + _the(support_label) + ': '
                            + '; '.join(pieces))
                if same:
                    sentence += (f'. Along the camera line, {_join(same)} '
                                 f'{"stand" if len(same) > 1 else "stands"} in front of '
                                 f'{_the(support_label)}')
                if far:
                    sentence += (f'. {_the(support_label).capitalize()} lies between the camera '
                                 f'and {_join(far)}, so {_join(far)} '
                                 f'{"are" if len(far) > 1 else "is"} behind it along the camera '
                                 'line, not necessarily behind it in world coordinates')
                composition_text.append(sentence + '.')
                trace.append(('anchor:' + shot.shot_id,
                              (camera_fact.fact_id if camera_fact else '',) +
                              tuple(station_ids)))
        # V4 has already resolved additional camera/footprint sides in its fact
        # store. Read those measurements directly; do not re-measure them.
        view = views.get(shot.shot_id) or {}
        frames = view.get('frames') or ()
        store = (compact or {}).get('facts')
        if frames and store is not None and frames[0].get('position') is not None:
            frame = frames[0]
            current_entities = {e.key: e for e in frame.get('scene_entities') or analysis.get('entities', ())}
            positions = [(key, fact) for key, fact in store.memo.items()
                         if key[0] == 'footprint_position' and key[-1] == 'shot initial frame' and fact is not None]
            grouped_positions = {}
            position_ids = []
            for key, camera_side in positions:
                anchor_id = camera_side.participants[1]
                if key[3] != 'camera' or key[1] != tuple(frame['position']) or anchor_id not in entities:
                    continue
                if camera_fact and anchor_id == camera_fact.typed_value().anchor_id:
                    continue
                cside = camera_side.value['side']
                if cside not in ('long_side_positive', 'long_side_negative'):
                    continue
                same, opposite = grouped_positions.setdefault(anchor_id, ([], []))
                for entity in characters:
                    actual = current_entities.get(entity.source_id)
                    if actual is None:
                        continue
                    person = next((fact for pkey, fact in positions if pkey[3] == entity.source_id
                                   and pkey[1] == tuple(actual.center) and fact.participants[1] == anchor_id), None)
                    if person is None or person.value['side'] not in ('long_side_positive', 'long_side_negative'):
                        continue
                    target = same if person.value['side'] == cside else opposite
                    if entity.label not in target:
                        target.append(entity.label)
                    position_ids.append(('anchor:' + shot.shot_id + ':' + entity.source_id,
                                         ('stored_footprint_position',)))
            for anchor_id, (same, opposite) in grouped_positions.items():
                pieces = []
                if same:
                    pieces.append(f"{_join(same)} {'are' if len(same) > 1 else 'is'} on the same "
                                  'long side as the camera')
                if opposite:
                    pieces.append(f"{_join(opposite)} {'are' if len(opposite) > 1 else 'is'} on the "
                                  'opposite long side from the camera')
                if pieces:
                    composition_text.append(f'At the first frame relative to '
                                            f'{entities[anchor_id].label}, '
                                            + '; '.join(pieces) + '.')
            trace.extend(position_ids)
        layout = _screen_layout_text(shot_facts, entities, realizer, support_id, registry)
        if layout:
            composition_text.append(layout)
        composition_text = [re.sub(r"(^|(?<=\. ))The ([^.]+)'s top-surface long axis runs",
                                   r"\1On screen, the \2's top-surface long axis runs", text)
                            for text in composition_text]
        lines.append('COMPOSITION: ' + (' '.join(composition_text)
                                        if composition_text else 'Not established.'))
        trace.extend(('COMPOSITION:' + shot.shot_id, fragment.fact_ids)
                     for fragment in composition + background_fragments)
        # Authored performance: structured speech first, then timed take
        # directions, then the storyboard's non-spatial performance clauses, then
        # the authored initial gestures.  Nothing spatial is taken from prose.
        gesture_by_actor = {}
        gesture_order = []
        for picture, gesture in gestures:
            matches = [entity for entity in characters if entity.picture == picture]
            if len(matches) != 1:
                continue
            name = matches[0].label
            if name not in gesture_by_actor:
                gesture_by_actor[name] = []
                gesture_order.append(name)
            gesture_by_actor[name].append(gesture)
        perf = []
        for speech_index, speech in enumerate(registry.speech, 1):
            if speech.start_s < end and speech.end_s > start:
                actor = entities.get(speech.actor_id)
                if actor is None:
                    diagnostics.append(f'{speech.event_id}: speaker identity is unresolved.')
                    continue
                if speech.start_s <= start:
                    perf.append(f'Speech event A{speech_index} is already in progress from the '
                                f'first frame and continues to {_event_time(speech.end_s)} s.')
                else:
                    perf.append(f'Speech event A{speech_index} begins at {_event_time(speech.start_s)} s '
                                f'and continues to {_event_time(speech.end_s)} s.')
        for when, text in events:
            if start <= when < end:
                perf.append(f'At {_time(when)} s, {_plain_names(text)}')
        grouped = {}
        grouped_order = []
        for direction in directions:
            direction_start, direction_end = direction.start, direction.end
            if not direction.timed and fps and fps > 0:
                direction_start = Decimal(math.ceil(direction_start * fps)) / fps
                direction_end = Decimal(math.ceil(direction_end * fps)) / fps
            instant = direction_start == direction_end and direction.timed
            if (start <= direction_start < end) if instant else (direction_start < end and direction_end > start):
                interval_start = max(start, direction_start)
                interval_end = interval_start if instant else min(end, direction_end)
                key = (interval_start, interval_end, direction.shot, direction.timed)
                if key not in grouped:
                    grouped[key] = []
                    grouped_order.append(key)
                if direction.text not in grouped[key]:
                    grouped[key].append(direction.text)
                trace.append(('storyboard:' + shot.shot_id, (f'take_prompt:shot_{direction.shot}',)))
        for key in grouped_order:
            timing = (f'at {_event_time(key[0])} s' if key[0] == key[1]
                      else f'{(_event_time if key[3] else _time)(key[0])}–{(_event_time if key[3] else _time)(key[1])} s')
            perf.append(f'Authored direction (spatial wording is unverified; {timing}; storyboard shot {key[2]}): '
                        + '; '.join(grouped[key]) + '.')
        if index == 0 and gesture_order:
            parts = [f'{name}: ' + '; '.join(_dedupe(gesture_by_actor[name]))
                     for name in gesture_order]
            perf.append('At take start: ' + '; '.join(parts) + '.')
        perf = list(dict.fromkeys(perf))
        lines.append('PERFORMANCE: ' + (' '.join(perf)
                                        if perf else 'No timed authored performance supplied for this interval.'))
        if perf:
            trace.append(('performance:' + shot.shot_id, ('original_take:TAKE PROMPT',) if events else ('structured_speech',)))
        realizer.fragments = []
        # Projection-only visibility changes and endpoint-only scale claims are not raster evidence.
        realizer._changes(shot.shot_id)
        changes = []
        for fragment in realizer.fragments:
            p = dict(fragment.parameters)
            p['visibility'] = []
            p['scale'] = []
            for move in p.get('camera', []):
                minutes_text, seconds_text = move['start'].split(':')
                move_start = Decimal(minutes_text) * 60 + Decimal(seconds_text)
                if move_start < start:
                    minutes = int(start // 60)
                    move['start'] = f'{minutes:02d}:{start - Decimal(minutes * 60):06.3f}'
            if p.get('camera') or p.get('character'):
                from .semantic_v2.realize import render_template
                changes.append(render_template(fragment.template_id, p))
                trace.append(('changes:' + shot.shot_id, fragment.fact_ids))
        character_ids = {entity.source_id for entity in characters}
        changes.extend(_raster_changes(views.get(shot.shot_id), states,
                                       {k: e.label for k, e in entities.items()}, fps,
                                       character_ids=character_ids) if fps > 0 else [])
        if states and views.get(shot.shot_id):
            trace.append(('frame_states:' + shot.shot_id, tuple(str(f['frame_index']) for f in views[shot.shot_id].get('frames', ()))))
        if changes:
            lines.append('CHANGES: ' + ' '.join(changes))
        else:
            boundary = (f' before the cut at {_time(end)} s' if index + 1 < len(shots)
                        else ' before the end of the take')
            lines.append('CHANGES: No camera or resolved character-composition change is recorded'
                         + boundary + '.')
    lines += ['', '[AUDIO]']
    if not registry.speech_complete:
        lines.append('Structured speech unavailable or incomplete: ' +
                     ('; '.join(registry.speech_unresolved) or 'contract marked incomplete') + '.')
    elif not registry.speech:
        lines.append('No structured speech events supplied.')
    if sound:
        lines.append('Authored sound environment: ' + ' '.join(sound))
        trace.append(('sound', ('original_take:TAKE PROMPT',)))
    for i, speech in enumerate(registry.speech, 1):
        actor = entities.get(speech.actor_id)
        if actor is None:
            diagnostics.append(f'{speech.event_id}: speaker identity is unresolved.')
            continue
        voice = ''
        if audio.get('speaker_id') == actor.source_id and audio.get('voice_id'):
            voice = f' | voice ({audio["voice_id"]})'
        lines.append(f'A{i} | Speaker: {actor.label} | <Subject {numbers[actor.source_id]}> | '
                     + (f'<Picture {actor.picture}>' if actor.picture else 'Picture unassigned')
                     + voice)
        addressee_name = speech_addressees.get(speech.event_id)
        lines.append('Addressee: ' + (addressee_name or 'not specified'))
        lines.append(f'Start: {_event_time(speech.start_s)} s | End: {_event_time(speech.end_s)} s | Language: {speech.language}')
        lines.append('Exact dialogue: ' + speech.text)
        trace.append(('speech:' + speech.event_id, ('structured_speech:' + speech.event_id,)))
        context = []
        cuts = _cuts_text(speech, shots, fps)
        if cuts:
            context.append(cuts)
        if speech.start_s == 0:
            context.append('Audible from the first frame; no duplicate utterance.')
        if registry.speech_complete and len(registry.speech) == 1:
            context.append('No other spoken line.')
        articulation = _articulation_sentence(prep.original_take, actor.label)
        if articulation:
            context.append(articulation)
        if audio.get('number') and audio.get('speaker_id') == actor.source_id:
            voice = f' ({audio["voice_id"]})' if audio.get('voice_id') else ''
            context.append(f'The <Audio {audio["number"]}> reference supplies vocal timbre for '
                           f'{actor.label}{voice} only; reproduce only the scripted A{i} words as '
                           'newly generated speech. No source audio signal is copied.')
        if context:
            lines.append(' '.join(context))
    if prep.original_take and not re.search(r'\b(?:music|score)\b', prep.original_take, re.I):
        lines.append('Non-diegetic music: none authored.')
    lines.append('[/AUDIO]')
    lines += ['', '[SPATIAL CONTEXT]']
    if spatial_context is not None:
        lines.append('CONTEXT STATUS: COMPLETE')
        sections = [('reference bindings', spatial_context.reference_bindings),
                    ('world layout', spatial_context.world_layout),
                    ('character staging', spatial_context.character_staging),
                    ('symbolic map', spatial_context.symbolic_map),
                    ('shot compositions', spatial_context.shot_compositions)]
        supplied = [name for name, section in sections if section]
        missing = [name for name, section in sections if not section]
        if supplied:
            lines.append('Sections supplied from the shared serialization: '
                         + ', '.join(supplied) + '.')
        if missing:
            lines.append('Sections unavailable from the current inputs: '
                         + ', '.join(missing) + '.')
        if not analysis:
            lines.append('Camera keyframes are unavailable: rendered frame data was not supplied.')
        lines.append('This layer is the shared V4 spatial serialization: the same resolved sections '
                     'that form PROMPT, formed once in one shared fact scope. Geometry is stated '
                     'once here; the readable sections above summarize it and never override it. '
                     'Sampled visibility, approximate bounds, unresolved geometry and peripheral '
                     'states keep their stated evidence limits. COMPLETE means every calculated '
                     'category that the current inputs provide is present; it does not assert '
                     'that a generated video is artistically correct.')
        lines.extend(_context_video_bindings(spatial_context.reference_bindings, video))
        lines.extend(spatial_context.world_layout)
        lines.extend(spatial_context.character_staging)
        if spatial_context.symbolic_map:
            lines.extend(spatial_context.symbolic_map)
        else:
            lines += ['[SPATIAL SYMBOLIC MAP v1.0]',
                      'Not formed for this export: the symbolic map was not requested.',
                      '[/SPATIAL SYMBOLIC MAP]']
        lines.extend(spatial_context.shot_compositions)
        lines.extend(_camera_keyframe_lines(analysis, shots, fps))
    else:
        lines.append('CONTEXT STATUS: INCOMPLETE')
        lines.append('No detailed spatial context was supplied with this export. The readable '
                     'scene card above covers the structured fact registry only; the rendered '
                     'frame states, screen maps and full world inventory are unavailable here. '
                     'This is not a full RCS v2.0 spatial export and must not be treated as one.')
        lines.append('Sections unavailable: reference bindings, world layout, character staging, '
                     'symbolic map, shot compositions and camera keyframes.')
        diagnostics.append('Detailed spatial context is unavailable; CONTEXT STATUS: INCOMPLETE.')
    lines.append('[/SPATIAL CONTEXT]')
    status = 'COMPLETE' if spatial_context is not None else 'INCOMPLETE'
    return ResolvedScene('\n'.join(lines) + '\n', tuple(trace), tuple(diagnostics),
                         context_status=status)


def serialize(registry, *, original_take='', reference_metadata='', storyboard_text='',
              analysis=None, compact=None, spatial_context=None, version=None,
              peripheral=None, report_object_occlusion=False, peripheral_enabled=True,
              registry_snapshot=None):
    """Return the resolved scene card for this take.

    ``version='2.1'`` (the default) returns the compact Context-IR export; ``'2.0'``
    returns the previous readable card plus the full V4 reconstruction layer, which is
    kept only as the regression reference. ``spatial_context`` is an internal Python
    value produced by ``spatial_facts.spatial_context_blocks``; it is not a node input.
    Without it the export is marked ``CONTEXT STATUS: INCOMPLETE`` and is never cached
    as a complete one.

    ``registry_snapshot`` is the canonical registry payload the Render node already
    formed for ``SPATIAL_FACTS_JSON``. When it is supplied, both outputs declare and
    carry the same bytes; when it is omitted, the snapshot is formed once here from the
    source registry before any card-local relabeling.
    """
    version = version or RCS_VERSION
    prep = _prepare(registry, original_take=original_take,
                    reference_metadata=reference_metadata,
                    storyboard_text=storyboard_text,
                    registry_snapshot=registry_snapshot)
    if version == '2.0':
        return _serialize_v20(prep, analysis=analysis, compact=compact,
                              spatial_context=spatial_context)
    from . import rcs_context_ir
    return rcs_context_ir.render(prep, analysis=analysis, compact=compact,
                                 spatial_context=spatial_context, peripheral=peripheral,
                                 report_object_occlusion=report_object_occlusion,
                                 peripheral_enabled=peripheral_enabled)
