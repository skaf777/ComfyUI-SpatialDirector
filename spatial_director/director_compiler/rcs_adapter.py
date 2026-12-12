"""Parse the already resolved Resolved Cinematic Scene (RCS).

The adapter reads structural boundaries only.  It never recomputes a spatial
relation from prose: geometry comes from the typed fact registry, and the RCS
supplies the resolved, already written scene card.  Every cross-source check
below rejects a take whose two inputs disagree instead of repairing it.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re

from .contracts import DirectorError, format_seconds
from ..semantic_v2.ontology import Predicate

_SCENE = re.compile(r'^RESOLVED CINEMATIC SCENE\s+(v\d+\.\d+[A-Za-z]?)\s*$')
_TAKE = re.compile(r'^Take:\s*(?P<title>.+?)\s*/\s*(?P<duration>[0-9.]+)\s*s\s*/\s*'
                   r'(?P<aspect>[0-9]+:[0-9]+)\s*/\s*(?P<fps>[0-9.]+)\s*fps\s*$')
_SECTION = re.compile(r'^\[(?P<name>[A-Z][A-Z0-9 /]*)\]$')
_CLOSE = re.compile(r'^\[/(?P<name>[A-Z][A-Z0-9 /]*)\]$')
_WORLD_FIELD = re.compile(r'^(?P<title>[A-Z][A-Z0-9 _/&-]{0,40}):\s*(?P<text>.*)$')
_SHOT = re.compile(r'^SHOT\s+(?P<number>\d+)\s*\|\s*(?P<start>[0-9.]+)\s*[–-]\s*'
                   r'(?P<end>[0-9.]+)\s*s\s*\|\s*frames\s+(?P<first>\d+)\s*[–-]\s*'
                   r'(?P<last>\d+)\s*$')
_PRESENT_FRAMES = re.compile(r'frames\s+(?P<first>\d+)\s*[–-]\s*(?P<last>\d+)')
_CHARACTER = re.compile(r'^(?P<label>.+?)\s*\|\s*<Picture\s+(?P<picture>\d+)>\s*\|\s*'
                        r'<Subject\s+(?P<subject>\d+)>\s*\|\s*(?P<description>.*)$')
_ENVIRONMENT = re.compile(r'^(?P<label>.+?)\s*\|\s*<Subject\s+(?P<subject>\d+)>\s*\|\s*'
                          r'(?P<description>.*)$')
_CAST_ENTRY = re.compile(r'^(?P<label>.+?)\s*\|\s*<Subject\s+(?P<subject>\d+)>\s*\|\s*'
                         r'(?P<rest>.*)$')
_PICTURE = re.compile(r'Picture\s+(?P<picture>\d+)\s*\|')
_VISIBLE_COUNT = re.compile(r'(?P<count>\d+)\s+confirmed visible character')
_SPEECH = re.compile(r'^A(?P<number>\d+)\s*\|\s*Speaker:\s*(?P<speaker>.+?)\s*\|\s*'
                     r'<Subject\s+(?P<subject>\d+)>\s*\|\s*<Picture\s+(?P<picture>\d+)>')
_ADDRESSEE = re.compile(r'^Addressee:\s*(?P<value>.+?)'
                        r'(?:\s*\|\s*(?:CODE|F)=[^|]*)?\s*$')
_INTERVAL = re.compile(r'^Start:\s*(?P<start>[0-9.]+)\s*s\s*\|\s*End:\s*(?P<end>[0-9.]+)'
                       r'\s*s\s*\|\s*Language:\s*(?P<language>.+?)\s*$')
_DIALOGUE = re.compile(r'^Exact dialogue:\s*(?P<text>.*)$')
_AUDIO_ENV = re.compile(r'^Authored sound environment:\s*(?P<text>.*)$')
_MUSIC = re.compile(r'^Non-diegetic music:\s*(?P<text>.*)$')
_PROXY = re.compile(r'^[A-Za-z][A-Za-z -]{0,24}?\b(?:mannequin in <Video\s+\d+>'
                    r'|proxy in the structural preview[^.]*)\.\s*', re.I)
_TOLERANCE = Decimal('0.0006')
_RECORD = re.compile(r'^(?:[A-Z][A-Z _/&-]{0,32}:\s*)?R(?P<number>\d{3})'
                     r'(?P<lock>\s+LOCK)?\s*\|\s*(?P<body>.*)$')
_HEADER_FIELD = re.compile(r'^(?P<key>[A-Z][A-Z0-9_]*(?: [A-Z][A-Z0-9_]*)*)[=:]\s*(?P<value>.*)$')


def _version_tuple(version: str) -> tuple[int, ...]:
    found = re.findall(r'\d+', version or '')
    return tuple(int(item) for item in found[:2]) or (0,)


_RECORD_SUFFIX = re.compile(r'\|\s*R(?P<number>\d{3})(?P<lock>\s+LOCK)?\s*$')


def _registry_codes(text):
    """code → name from the ENTITY REGISTRY rows, used to address suffix records."""
    codes = {}
    for line in text.lstrip('\ufeff').splitlines():
        parts = [part.strip() for part in line.split('|')]
        if len(parts) >= 3 and re.fullmatch(r'[WDAVOLPC][0-9A-Z]{1,2}', parts[0]):
            codes[parts[2]] = parts[0]
    return codes


def parse_context_records(text: str, shot_ids=()) -> tuple[RcsContextRecord, ...]:
    """Read the v2.1 ``Rnnn [LOCK] | ...`` records in document order.

    A record keeps the identifiers it was written with: the enclosing section name, the
    entity codes or source ids its body starts with, and the ``F=`` fact list when the
    body carries one. Cast lines carry their record id at the end so the readable
    ``Label | <Subject n> | Picture n`` prefix stays in place; both placements are read.
    Records are an index over already resolved data, so nothing here reconstructs
    geometry.
    """
    if not isinstance(text, str):
        return ()
    by_name = _registry_codes(text)
    records = []
    section = ''
    shot_id = None
    shot_index = 0
    for line in text.lstrip('\ufeff').splitlines():
        stripped = line.strip()
        marker = _SECTION.match(stripped)
        if marker:
            section, shot_id = marker.group('name').strip(), None
            continue
        if _CLOSE.match(stripped):
            section, shot_id = '', None
            continue
        header = _SHOT.match(stripped)
        if header:
            shot_id = shot_ids[shot_index] if shot_index < len(shot_ids) else None
            shot_index += 1
            continue
        match = _RECORD.match(stripped)
        suffix = None if match else _RECORD_SUFFIX.search(stripped)
        if not match and not suffix:
            continue
        number = match.group('number') if match else suffix.group('number')
        lock = match.group('lock') if match else suffix.group('lock')
        body = match.group('body') if match else stripped
        entity_ids = []
        for token in (part.strip() for part in body.split('|')):
            if re.fullmatch(r'[WDAVOLPC][0-9A-Z]{1,2}', token):
                entity_ids.append(token)
            else:
                break
        if not entity_ids:
            first = body.split('|', 1)[0].strip()
            if first in by_name:
                entity_ids.append(by_name[first])
        fact_ids = []
        found = re.search(r'(?:\||^)\s*F=(?P<ids>[0-9A-Za-z_,]+)', body)
        if found:
            fact_ids = [item for item in found.group('ids').split(',') if item]
        records.append(RcsContextRecord(
            record_id='R' + number, section=section, entity_ids=tuple(entity_ids),
            shot_id=shot_id, fact_ids=tuple(fact_ids), protected=bool(lock),
            text=body))
    return tuple(records)


_COUNT_LINE = re.compile(r'^SCENE\s*\|(?P<body>.*)$')


def declared_counts(text: str) -> tuple[tuple[str, int], ...]:
    """The ``SCENE | entities=… | characters=…`` counts of an RCS v2.1 context header."""
    if not isinstance(text, str):
        return ()
    found = []
    for line in text.lstrip('\ufeff').splitlines():
        match = _COUNT_LINE.match(line.strip())
        if not match:
            continue
        for part in match.group('body').split('|'):
            key, _, value = part.partition('=')
            key, value = key.strip(), value.strip()
            if key and value.isdigit():
                found.append((key, int(value)))
    return tuple(found)


def context_header(text: str) -> tuple[tuple[str, str], ...]:
    """The ``KEY=value`` declarations of an RCS v2.1 ``[CONTEXT HEADER]`` block."""
    if not isinstance(text, str):
        return ()
    lines = text.lstrip('\ufeff').splitlines()
    body = _region(lines, _sections(lines), 'CONTEXT HEADER')
    found = []
    for line in body:
        match = _HEADER_FIELD.match(line.strip())
        if match:
            found.append((match.group('key'), match.group('value').strip()))
    return tuple(found)



class RcsError(DirectorError):
    """The resolved scene card is malformed or disagrees with the facts contract."""


@dataclass(frozen=True)
class RcsIdentity:
    label: str
    subject_number: int
    picture_number: int
    description: str


@dataclass(frozen=True)
class RcsEnvironment:
    label: str
    subject_number: int
    description: str


@dataclass(frozen=True)
class RcsCastEntry:
    label: str
    subject_number: int
    picture_number: int | None
    text: str


@dataclass(frozen=True)
class RcsContextRecord:
    """One addressable record of an RCS v2.1 compact Context-IR card."""

    record_id: str
    section: str
    entity_ids: tuple[str, ...]
    shot_id: str | None
    fact_ids: tuple[str, ...]
    protected: bool
    text: str


@dataclass(frozen=True)
class RcsShot:
    number: int
    shot_id: str
    displayed_start: Decimal
    displayed_end: Decimal
    first_frame: int
    last_frame: int
    camera: str
    cast_header: str
    cast: tuple[RcsCastEntry, ...]
    cast_note: str
    composition: str
    performance: str
    changes: str


@dataclass(frozen=True)
class RcsSpeech:
    number: int
    speaker: str
    subject_number: int
    picture: int
    addressee: str | None
    start_s: Decimal
    end_s: Decimal
    language: str
    text: str


@dataclass(frozen=True)
class ResolvedSceneCard:
    version: str
    title: str
    duration_s: Decimal
    aspect: str
    fps: Decimal
    identities: tuple[RcsIdentity, ...]
    environment: RcsEnvironment | None
    environment_text: str
    architecture_text: str
    anchor_fields: tuple[tuple[str, str], ...]
    staging_text: str
    shots: tuple[RcsShot, ...]
    speech: tuple[RcsSpeech, ...]
    soundscape: str
    music: str
    video_number: int | None
    context_header: tuple[tuple[str, str], ...] = ()
    records: tuple[RcsContextRecord, ...] = ()


def _sections(lines: list[str]):
    found = []
    for index, line in enumerate(lines):
        match = _SECTION.match(line.strip())
        if match:
            found.append((match.group('name').strip(), index))
        elif _CLOSE.match(line.strip()):
            found.append(('/' + _CLOSE.match(line.strip()).group('name').strip(), index))
    return found


def _section_body(lines, sections, name):
    """One section as a single line, without its blank lines."""
    return ' '.join(line.strip() for line in _region(lines, sections, name) if line.strip())


def _region(lines, sections, name):
    marks = {key: index for key, index in sections}
    start = marks.get(name)
    if start is None:
        return []
    following = sorted(index for key, index in sections if index > start)
    end = following[0] if following else len(lines)
    return lines[start + 1:end]


def _decimal(value, where):
    try:
        number = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise RcsError(f'{where}: invalid decimal {value!r}') from exc
    if not number.is_finite():
        raise RcsError(f'{where}: invalid decimal {value!r}')
    return number


def _clean_appearance(description: str) -> str:
    text = _PROXY.sub('', description.strip()).strip()
    return text if text and text != 'Appearance not supplied.' else ''


_VIDEO_LINE = re.compile(r'^<Video\s+(?P<number>\d+)>\s*\|', re.I)
_AUDIO_LINE = re.compile(r'^<Audio\s+(?P<number>\d+)>\s*\|', re.I)


def _parse_identity(lines):
    identities = []
    environment = None
    for line in lines:
        text = line.strip()
        if not text:
            continue
        if _VIDEO_LINE.match(text) or _AUDIO_LINE.match(text):
            continue
        match = _CHARACTER.match(text)
        if match:
            identities.append(RcsIdentity(
                label=match.group('label').strip(),
                subject_number=int(match.group('subject')),
                picture_number=int(match.group('picture')),
                description=_clean_appearance(match.group('description'))))
            continue
        match = _ENVIRONMENT.match(text)
        if match:
            if environment is not None:
                raise RcsError('[IDENTITY] declares more than one environment subject')
            environment = RcsEnvironment(
                label=match.group('label').strip(),
                subject_number=int(match.group('subject')),
                description=match.group('description').strip())
            continue
        raise RcsError(f'[IDENTITY] line is neither a character nor an environment entry: {text[:120]}')
    return tuple(identities), environment


def _parse_world(lines):
    environment = architecture = staging = ''
    anchors = []
    for line in lines:
        text = line.strip()
        if not text:
            continue
        match = _WORLD_FIELD.match(text)
        if not match:
            raise RcsError(f'[WORLD] line has no resolvable field label: {text[:120]}')
        title = match.group('title').strip()
        value = match.group('text').strip()
        if title == 'ENVIRONMENT':
            environment = value
        elif title == 'ARCHITECTURE':
            architecture = value
        elif title == 'STAGING':
            staging = value
        else:
            anchors.append((title, value))
    return environment, architecture, tuple(anchors), staging


def _parse_cast(lines):
    entries = []
    notes = []
    for line in lines:
        text = line.strip()
        if not text:
            continue
        match = _CAST_ENTRY.match(text)
        if not match:
            notes.append(text)
            continue
        picture = _PICTURE.search(text)
        entries.append(RcsCastEntry(
            label=match.group('label').strip(),
            subject_number=int(match.group('subject')),
            picture_number=int(picture.group('picture')) if picture else None,
            text=text))
    return tuple(entries), ' '.join(notes)


def _parse_shots(lines, shot_ids):
    starts = [(index, match) for index, line in enumerate(lines)
              if (match := _SHOT.match(line.strip()))]
    if not starts:
        raise RcsError('[SHOTS] contains no SHOT cards')
    shots = []
    for position, (index, match) in enumerate(starts):
        end = starts[position + 1][0] if position + 1 < len(starts) else len(lines)
        number = int(match.group('number'))
        if number != position + 1:
            raise RcsError(f'[SHOTS] shot numbers are not consecutive: found SHOT {number} '
                           f'at position {position + 1}')
        fields = {}
        current = None
        body = lines[index + 1:end]
        for line in body:
            text = line.strip()
            if not text:
                continue
            label = None
            for candidate in ('CAMERA', 'COMPOSITION', 'PERFORMANCE', 'CHANGES'):
                if text.startswith(candidate + ':'):
                    label = candidate
                    break
            if label:
                current = label
                fields.setdefault(label, []).append(text[len(label) + 1:].strip())
            elif text.startswith('CAST') and text.rstrip().endswith(':'):
                current = 'CAST'
                fields.setdefault('CAST', []).append(text)
            elif current is not None:
                fields[current].append(text)
        missing = [name for name in ('CAMERA', 'CAST', 'COMPOSITION', 'CHANGES')
                   if name not in fields]
        if missing:
            raise RcsError(f'SHOT {number:02d} is missing {", ".join(missing)}')
        cast_lines = fields['CAST']
        cast, note = _parse_cast(cast_lines[1:])
        if position >= len(shot_ids):
            raise RcsError('RCS contains more shots than the structured contract')
        shots.append(RcsShot(
            number=number,
            shot_id=shot_ids[position],
            displayed_start=_decimal(match.group('start'), f'SHOT {number:02d} start'),
            displayed_end=_decimal(match.group('end'), f'SHOT {number:02d} end'),
            first_frame=int(match.group('first')),
            last_frame=int(match.group('last')),
            camera=' '.join(fields['CAMERA']).strip(),
            cast_header=cast_lines[0].strip(),
            cast=cast,
            cast_note=note,
            composition=' '.join(fields['COMPOSITION']).strip(),
            performance=' '.join(fields.get('PERFORMANCE') or ()).strip(),
            changes=' '.join(fields.get('CHANGES') or ()).strip()))
    return tuple(shots)


def _parse_audio(lines):
    soundscape = ''
    music = ''
    events = []
    current = None
    for line in lines:
        text = line.strip()
        if not text:
            continue
        match = _SPEECH.match(text)
        if match:
            current = {
                'number': int(match.group('number')),
                'speaker': match.group('speaker').strip(),
                'subject': int(match.group('subject')),
                'picture': int(match.group('picture')),
            }
            events.append(current)
            continue
        match = _ADDRESSEE.match(text)
        if match and current is not None:
            value = match.group('value').strip()
            current['addressee'] = None if value.lower() == 'not specified' else value
            continue
        match = _INTERVAL.match(text)
        if match and current is not None:
            current['start'] = _decimal(match.group('start'), 'speech start')
            current['end'] = _decimal(match.group('end'), 'speech end')
            current['language'] = match.group('language').strip()
            continue
        match = _DIALOGUE.match(text)
        if match and current is not None:
            current['text'] = match.group('text').strip()
            continue
        match = _AUDIO_ENV.match(text)
        if match:
            soundscape = match.group('text').strip()
            continue
        match = _MUSIC.match(text)
        if match:
            music = match.group('text').strip()
    speech = []
    for index, event in enumerate(events):
        missing = [key for key in ('start', 'end', 'language', 'text') if key not in event]
        if missing:
            raise RcsError(f'A{event["number"]}: speech event is missing {", ".join(missing)}')
        speech.append(RcsSpeech(
            number=event['number'], speaker=event['speaker'],
            subject_number=event['subject'], picture=event['picture'],
            addressee=event.get('addressee'),
            start_s=event['start'], end_s=event['end'],
            language=event['language'], text=event['text']))
    return tuple(speech), soundscape, music


# --- consistency with the structured contract --------------------------------------------------------------------


def _characters(registry):
    return tuple(registry.characters())


def _shot_character_states(registry, shot_id):
    entity_map = registry.entity_map()
    characters = {entity.source_id for entity in registry.characters()}
    states = {}
    for fact in registry.in_shot(shot_id):
        if fact.predicate != Predicate.VISIBILITY or fact.subject_id not in characters:
            continue
        if entity_map.get(fact.subject_id) is None:
            continue
        states[fact.subject_id] = fact.typed_value().category
    return states


def _shot_bounds(registry, shot_id):
    confirmed, approximate, objects = [], [], []
    entity_map = registry.entity_map()
    for fact in registry.in_shot(shot_id):
        if fact.predicate != Predicate.SCREEN_BOUNDS:
            continue
        entity = entity_map.get(fact.subject_id)
        if entity is None:
            continue
        if entity.is_character:
            if fact.typed_value().bounds_type == 'visible':
                confirmed.append(entity.source_id)
            else:
                approximate.append(entity.source_id)
        else:
            objects.append(entity.source_id)
    return tuple(sorted(confirmed)), tuple(sorted(approximate)), tuple(sorted(objects))


def _visible_count(cast_header: str) -> int | None:
    match = _VISIBLE_COUNT.search(cast_header)
    return int(match.group('count')) if match else None


def _check_take(card, registry):
    duration = Decimal(registry.duration_s)
    if abs(card.duration_s - duration) > _TOLERANCE:
        raise RcsError(f'RCS take duration {card.duration_s} s does not match the structured '
                       f'contract duration {duration} s')
    if Decimal(card.fps) != Decimal(registry.fps):
        raise RcsError(f'RCS frame rate {card.fps} does not match the structured contract '
                       f'frame rate {registry.fps}')
    if card.aspect != str(registry.aspect):
        raise RcsError(f'RCS aspect {card.aspect} does not match the structured contract '
                       f'aspect {registry.aspect}')
    shots = tuple(sorted(registry.shots, key=lambda shot: shot.index))
    if len(card.shots) != len(shots):
        raise RcsError(f'RCS contains {len(card.shots)} shots but the structured contract '
                       f'contains {len(shots)}')
    fps = Decimal(registry.fps)
    for parsed, record in zip(card.shots, shots):
        if parsed.shot_id != record.shot_id:
            raise RcsError(f'SHOT {parsed.number:02d}: shot identity does not match the contract')
        if not record.frame_indices:
            raise RcsError(f'{record.shot_id}: the structured contract has no frame membership')
        if parsed.first_frame != record.frame_indices[0] or \
                parsed.last_frame != record.frame_indices[-1]:
            raise RcsError(f'SHOT {parsed.number:02d}: RCS frames '
                           f'{parsed.first_frame}-{parsed.last_frame} disagree with the contract '
                           f'frames {record.frame_indices[0]}-{record.frame_indices[-1]}')
        actual_start = Decimal(record.frame_indices[0]) / fps
        actual_end = Decimal(record.frame_indices[-1] + 1) / fps
        if abs(parsed.displayed_start - actual_start) > _TOLERANCE:
            raise RcsError(f'SHOT {parsed.number:02d}: displayed start '
                           f'{parsed.displayed_start} s disagrees with frame-derived '
                           f'{actual_start} s')
        if abs(parsed.displayed_end - actual_end) > _TOLERANCE:
            raise RcsError(f'SHOT {parsed.number:02d}: displayed end {parsed.displayed_end} s '
                           f'disagrees with frame-derived {actual_end} s')


def _check_identity(card, registry):
    characters = {entity.label.casefold(): entity for entity in registry.characters()}
    parsed = {}
    for identity in card.identities:
        key = identity.label.casefold()
        if key in parsed:
            raise RcsError(f'[IDENTITY] repeats the label {identity.label!r}')
        parsed[key] = identity
        entity = characters.get(key)
        if entity is None:
            raise RcsError(f'[IDENTITY] lists an unknown character {identity.label!r}')
        if entity.picture is None:
            raise RcsError(f'{identity.label}: the structured contract has no Picture binding')
        if int(entity.picture) != identity.picture_number:
            raise RcsError(f'{identity.label}: RCS Picture {identity.picture_number} disagrees '
                           f'with the contract Picture {entity.picture}')
    missing = set(characters) - set(parsed)
    if missing:
        raise RcsError('[IDENTITY] does not list ' + ', '.join(sorted(missing)))
    known = {identity.subject_number for identity in card.identities}
    if card.environment is not None:
        if card.environment.subject_number in known:
            raise RcsError('[IDENTITY] reuses a subject number for the environment')
        known.add(card.environment.subject_number)
    if len(known) != len(card.identities) + (1 if card.environment else 0):
        raise RcsError('[IDENTITY] subject numbers are not unique')


def _check_shots(card, registry):
    characters = {entity.label.casefold(): entity for entity in registry.characters()}
    by_id = {entity.source_id: entity for entity in registry.characters()}
    numbers = {identity.label.casefold(): identity.subject_number
               for identity in card.identities}
    for shot in card.shots:
        states = _shot_character_states(registry, shot.shot_id)
        cast_ids = set()
        for entry in shot.cast:
            entity = characters.get(entry.label.casefold())
            if entity is None:
                raise RcsError(f'SHOT {shot.number:02d}: cast lists an unknown character '
                               f'{entry.label!r}')
            if entry.subject_number != numbers.get(entry.label.casefold()):
                raise RcsError(f'SHOT {shot.number:02d}: {entry.label} subject number '
                               f'{entry.subject_number} disagrees with [IDENTITY]')
            if entity.picture is not None and entry.picture_number is not None and \
                    int(entity.picture) != entry.picture_number:
                raise RcsError(f'SHOT {shot.number:02d}: {entry.label} Picture '
                               f'{entry.picture_number} disagrees with the contract Picture '
                               f'{entity.picture}')
            cast_ids.add(entity.source_id)
        if cast_ids != set(states):
            missing = sorted(by_id[key].label for key in set(states) - cast_ids)
            extra = sorted(by_id[key].label for key in cast_ids - set(states))
            raise RcsError(f'SHOT {shot.number:02d}: cast membership disagrees with the '
                           f'contract (missing {missing}, extra {extra})')
        confirmed, approximate, _ = _shot_bounds(registry, shot.shot_id)
        declared = _visible_count(shot.cast_header)
        if declared is not None and declared != len(confirmed):
            raise RcsError(f'SHOT {shot.number:02d}: RCS declares {declared} confirmed visible '
                           f'characters but the contract confirms {len(confirmed)}')


def _check_speech(card, registry):
    records = tuple(registry.speech)
    if len(card.speech) != len(records):
        raise RcsError(f'RCS contains {len(card.speech)} speech events but the structured '
                       f'contract contains {len(records)}')
    labels = {entity.source_id: entity.label for entity in registry.characters()}
    for parsed, record in zip(card.speech, records):
        if parsed.speaker.casefold() != labels.get(record.actor_id, '').casefold():
            raise RcsError(f'A{parsed.number}: speaker {parsed.speaker!r} disagrees with the '
                           f'contract speaker {labels.get(record.actor_id)!r}')
        if parsed.picture != int(record.picture):
            raise RcsError(f'A{parsed.number}: speaker Picture disagrees with the contract')
        if abs(parsed.start_s - Decimal(record.start_s)) > _TOLERANCE or \
                abs(parsed.end_s - Decimal(record.end_s)) > _TOLERANCE:
            raise RcsError(f'A{parsed.number}: RCS speech interval disagrees with the contract')
        if parsed.language.casefold() != str(record.language).casefold():
            raise RcsError(f'A{parsed.number}: language disagrees with the contract')
        if parsed.text != record.text:
            raise RcsError(f'A{parsed.number}: dialogue text disagrees with the contract')


def parse_rcs(text: str, registry) -> ResolvedSceneCard:
    """Parse the RCS and verify that it describes the same take as ``registry``."""
    if not isinstance(text, str) or not text.strip():
        raise RcsError('RESOLVED_CINEMATIC_SCENE is empty')
    lines = text.lstrip('\ufeff').splitlines()
    scene = None
    take = None
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if scene is None:
            scene = _SCENE.match(stripped)
            if scene is None:
                raise RcsError('RESOLVED_CINEMATIC_SCENE does not start with a recognised '
                               f'RCS header: {stripped[:120]}')
            continue
        take = _TAKE.match(stripped)
        break
    if take is None:
        raise RcsError('RCS has no readable Take header')
    sections = _sections(lines)
    if not sections:
        raise RcsError('RCS has no section boundaries')

    identity_lines = _region(lines, sections, 'IDENTITY')
    identities, environment = _parse_identity(identity_lines)
    environment_text, architecture, anchors, staging = _parse_world(
        _region(lines, sections, 'WORLD'))
    if _version_tuple(scene.group(1)) >= (2, 1) and not (environment_text or architecture
                                                         or staging):
        # v2.1 keeps no readable [WORLD] card. The canonical records are the world
        # statement, so the compiler reads them instead of a second narrative copy.
        architecture = _section_body(lines, sections, 'WORLD LAYOUT')
        staging = _section_body(lines, sections, 'CHARACTER STAGING')
        if environment is not None:
            environment_text = environment.description
    shots = tuple(sorted(registry.shots, key=lambda shot: shot.index))
    parsed_shots = _parse_shots(_region(lines, sections, 'SHOTS'),
                                tuple(shot.shot_id for shot in shots))
    speech, soundscape, music = _parse_audio(_region(lines, sections, 'AUDIO'))
    video = re.search(r'<Video\s+(\d+)>\s*\|', '\n'.join(identity_lines))
    manifest_video = set(int(x) for line in _region(lines, sections, 'REFERENCE MANIFEST')
                         if line.strip().startswith('VIDEO |')
                         for x in re.findall(r'<Video\s+(\d+)>', line))
    declared_video = manifest_video | ({int(video.group(1))} if video else set())
    if len(declared_video) > 1:
        raise RcsError('REFERENCE_BINDING_CONFLICT: IDENTITY and REFERENCE MANIFEST disagree')
    video_number = next(iter(declared_video), None)

    card = ResolvedSceneCard(
        version=scene.group(1),
        title=take.group('title').strip(),
        duration_s=_decimal(take.group('duration'), 'take duration'),
        aspect=take.group('aspect'),
        fps=_decimal(take.group('fps'), 'take frame rate'),
        identities=identities,
        environment=environment,
        environment_text=environment_text,
        architecture_text=architecture,
        anchor_fields=anchors,
        staging_text=staging,
        shots=parsed_shots,
        speech=speech,
        soundscape=soundscape,
        music=music,
        video_number=video_number,
        context_header=context_header(text),
        records=(parse_context_records(text, tuple(shot.shot_id for shot in shots))
                 if _version_tuple(scene.group(1)) >= (2, 1) else ()))

    _check_take(card, registry)
    _check_identity(card, registry)
    _check_shots(card, registry)
    _check_speech(card, registry)
    return card


def shot_bounds(card: ResolvedSceneCard, registry):
    """Actual shot intervals from frame membership, never from the storyboard.

    Six fractional digits are the contract's numeric encoding; the frame-derived
    value is quantized once here so packet, validation and text agree.
    """
    fps = Decimal(registry.fps)
    step = Decimal('0.000001')
    records = {shot.shot_id: shot for shot in registry.shots}
    result = []
    for shot in card.shots:
        record = records[shot.shot_id]
        start = (Decimal(record.frame_indices[0]) / fps).quantize(step)
        end = (Decimal(record.frame_indices[-1] + 1) / fps).quantize(step)
        result.append((shot.shot_id, start, end))
    return tuple(result)


def visible_entities(registry, shot_id):
    confirmed, approximate, objects = _shot_bounds(registry, shot_id)
    return confirmed, approximate, objects


def character_states(registry, shot_id):
    return tuple(sorted(_shot_character_states(registry, shot_id).items()))


def format_shot_interval(start_s, end_s):
    return f'{format_seconds(start_s)}–{format_seconds(end_s)} s'
