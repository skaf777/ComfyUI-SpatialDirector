"""Serialize adapted-storyboard speech into the machine-readable V4 block.

The module has two clearly separated jobs:

``require_structured_speech``
    The active workflow.  The structured block authored upstream is the only
    authoritative source of speech; a missing block is an error, never an
    empty take.  No natural-language speaker resolution runs here.

``build_speech_block``
    The legacy importer, kept only to import old scenes.  When the structured
    block is present it is normalised and returned unchanged; when it is absent
    the historical prose scanner runs so that archived storyboards still load.

The H3 compiler never re-derives speaker, language or timing from prose: it
reads the resolved ``FactRegistry.speech`` records, which come from this block.
"""
from decimal import Decimal, InvalidOperation
import json
import re

SCHEMA = 'spatialdirector.speech/1'
OPEN = '[SPEECH EVENTS]'
CLOSE = '[/SPEECH EVENTS]'
CONTRACT_OPEN = '[SPEECH EVENTS CONTRACT]'
CONTRACT_CLOSE = '[/SPEECH EVENTS CONTRACT]'

REQUIRED = 'STRUCTURED_SPEECH_REQUIRED'
INCOMPLETE = 'STRUCTURED_SPEECH_INCOMPLETE'

_TIME = r'\d{2}:\d{2}\.\d{3}'
_PAIR = rf'({_TIME})\s*[–-]\s*({_TIME})'
_SPEECH = re.compile(
    rf'(?P<speaker>[^.;\n]{{1,180}}?)\s+says\s+in\s+'
    rf'(?P<language>[A-Za-z][A-Za-z -]*?)'
    rf'(?:\s*,\s*from\s+(?P<start>{_TIME})\s+to\s+(?P<end>{_TIME}))?'
    rf'\s*:\s*["“](?P<text>[^"”]*)["”]', re.I)
_SAYS = re.compile(r'\bsays\s+in\s+', re.I)
_SHOT = re.compile(r'^Shot\s+\d+\s*\|', re.M | re.I)
_PICTURE = re.compile(r'<Picture\s+(\d+)>')
_FROM_TO = re.compile(rf'\bfrom\s+({_TIME})\s+to\s+({_TIME})', re.I)
_PREFIX_PAIR = re.compile(rf'{_PAIR}\s*[,;:]', re.I)
_FOLLOWING = re.compile(rf'^\s*\(speech\s+{_PAIR}', re.I)
_PAIR_OR_TO = rf'({_TIME})\s*(?:[–-]|to)\s*({_TIME})'
_FOLLOWING_INTERVAL = re.compile(
    rf'\bSpeech\s+(?:interval\s*:?\s*)?{_PAIR_OR_TO}[.;,]', re.I)
_SPEAKS_BETWEEN = re.compile(
    rf'\b(?:speaks|speak)\s+between\s+({_TIME})\s+and\s+({_TIME})', re.I)
_BETWEEN_SPEAKS = re.compile(
    rf'\bBetween\s+({_TIME})\s+and\s+({_TIME})[^.\n]{{0,100}}\bspeaks\b', re.I)


def _normalise(value):
    return re.sub(r'\s+', ' ', value or '').strip().lower()


def _seconds(value):
    minutes, seconds = value.split(':')
    return Decimal(minutes) * 60 + Decimal(seconds)


def _line_at(text, position):
    start = text.rfind('\n', 0, position) + 1
    end = text.find('\n', position)
    return text[start:end if end >= 0 else len(text)].strip()


def _speaker_key(speaker_text, names, pictures, characters):
    """Resolve one speaker without guessing from the shot cast."""
    picture_keys = []
    for token in _PICTURE.findall(speaker_text):
        picture = int(token)
        matches = [key for key, value in pictures.items()
                   if value == picture and key in characters]
        if len(matches) == 1:
            picture_keys.append(matches[0])

    name_text = _PICTURE.sub(' ', speaker_text)
    name_text = re.sub(r'[()\[\]{}]', ' ', name_text)
    name_text = name_text.strip(' \t\r\n.,:;—–-')
    by_name = {}
    for key, value in names.items():
        if key not in characters:
            continue
        by_name[_normalise(value)] = key
        by_name.setdefault(_normalise(key), key)
    name_key = by_name.get(_normalise(name_text))
    if name_key is None:
        # The speaker phrase may contain an action before the name; use the
        # last known character name nearest to "says".
        matches = []
        for label, key in by_name.items():
            if not label:
                continue
            for found in re.finditer(r'(?<!\w)' + re.escape(label) + r'(?!\w)',
                                     _normalise(name_text)):
                matches.append((found.end(), key))
        if matches:
            matches.sort()
            name_key = matches[-1][1]

    candidates = picture_keys + ([name_key] if name_key else [])
    unique = list(dict.fromkeys(candidates))
    return unique[0] if len(unique) == 1 else None


def _timing(paragraph, match, offset=0):
    """Resolve one explicit timing for the speech sentence."""
    start = match.start() - offset
    end = match.end() - offset
    pipe = paragraph.rfind('|', 0, start)
    segment_start = pipe + 1 if pipe >= 0 else 0
    before = paragraph[segment_start:start]
    prefix = paragraph[segment_start:end]
    after = paragraph[end:]
    says_at = paragraph.lower().find('says in', start, end)
    if says_at < 0:
        says_at = end
    says_at -= segment_start
    candidates = []
    if match.group('start') and match.group('end'):
        candidates.append((match.group('start'), match.group('end')))

    for found in _FROM_TO.finditer(prefix):
        if found.end() > says_at:
            continue
        if not re.search(r'[.!?]\s', prefix[found.end():says_at]):
            candidates.append(found.groups())
    for found in _PREFIX_PAIR.finditer(prefix):
        if found.end() > says_at:
            continue
        if not re.search(r'[.!?]\s', prefix[found.end():says_at]):
            candidates.append(found.groups())
    following = _FOLLOWING.search(after)
    if following:
        candidates.append(following.groups())
    next_says = _SAYS.search(after)
    interval_area = after[:next_says.start()] if next_says else after
    interval = _FOLLOWING_INTERVAL.search(interval_area)
    if interval:
        candidates.append(interval.groups())
    for found in _SPEAKS_BETWEEN.finditer(before):
        candidates.append(found.groups())
    for found in _BETWEEN_SPEAKS.finditer(before):
        candidates.append(found.groups())

    unique = list(dict.fromkeys(candidates))
    return unique[0] if len(unique) == 1 else None


def _generated_block(prompt):
    start = re.search(r'(?m)^\[SPEECH EVENTS\]\s*$', prompt)
    if start is None:
        return None
    close = re.search(r'(?m)^\[/SPEECH EVENTS\]\s*$', prompt[start.end():])
    if close is None:
        raise ValueError('unclosed [SPEECH EVENTS] block')
    block_end = start.end() + close.end()
    if re.search(r'(?m)^\[SPEECH EVENTS\]\s*$', prompt[block_end:]):
        raise ValueError('duplicate [SPEECH EVENTS] block')
    try:
        data = json.loads(prompt[start.end():start.end() + close.start()].strip())
    except json.JSONDecodeError as exc:
        raise ValueError('invalid [SPEECH EVENTS] JSON') from exc
    if not isinstance(data, dict) or data.get('schema') != SCHEMA:
        raise ValueError('unsupported [SPEECH EVENTS] schema')
    if not isinstance(data.get('events'), list):
        raise ValueError('[SPEECH EVENTS] events must be an array')
    outside = prompt[:start.start()] + prompt[block_end:]
    for event in data['events']:
        if not isinstance(event, dict):
            continue
        quote = event.get('source_quote')
        text = event.get('text')
        if isinstance(quote, str) and quote.strip() and quote in outside:
            continue
        replacement = next((line.strip() for line in outside.splitlines()
                            if isinstance(text, str) and text and text in line), None)
        if replacement:
            event['source_quote'] = replacement
        else:
            event.pop('source_quote', None)
    return data


def normalize_speech_block(data, pictures, characters, *, start_s=None, end_s=None):
    """Validate structured speech against the character registry without guessing identities."""
    if not isinstance(data, dict) or data.get('schema') != SCHEMA:
        raise ValueError('unsupported [SPEECH EVENTS] schema')
    raw = data.get('events')
    if not isinstance(raw, list):
        raise ValueError('[SPEECH EVENTS] events must be an array')
    complete = data.get('complete', True)
    unresolved = data.get('unresolved', [])
    if not isinstance(complete, bool) or not isinstance(unresolved, list) or any(
            not isinstance(item, str) or not item.strip() for item in unresolved):
        raise ValueError('invalid [SPEECH EVENTS] completeness fields')
    if complete and unresolved:
        raise ValueError('complete speech block contains unresolved entries')
    events = []
    used_ids = set()
    for event in raw:
        if not isinstance(event, dict):
            raise ValueError('Invalid speech event record')
        event_id = event.get('event_id')
        if event_id is None or event_id == '':
            continue
        if not isinstance(event_id, str) or not event_id.strip():
            raise ValueError('Invalid speech event_id')
        if event_id in used_ids:
            raise ValueError(f'Duplicate speech event_id: {event_id}')
        used_ids.add(event_id)
    allowed = {'event_id', 'actor_id', 'picture', 'language', 'start_s', 'end_s', 'text',
               'source_quote', 'actor_name', 'original_start_s', 'original_end_s', 'addressee', 'addressee_ids'}
    required = {'actor_id', 'picture', 'language', 'start_s', 'end_s', 'text'}
    for index, source in enumerate(raw, 1):
        event = dict(source)
        missing, extra = required - event.keys(), event.keys() - allowed
        if missing or extra:
            raise ValueError(f'speech event fields: missing {sorted(missing)}, unknown {sorted(extra)}')
        if not event.get('event_id'):
            event_id = f'speech_{index:02d}'
            if event_id in used_ids:
                raise ValueError(f'Ambiguous speech event_id: {event_id}')
            event['event_id'] = event_id
            used_ids.add(event_id)
        actor_id = event['actor_id']
        if not isinstance(actor_id, str) or actor_id not in characters:
            raise ValueError(f'unknown speech actor {actor_id!r}')
        picture = event['picture']
        if isinstance(picture, str):
            match = re.fullmatch(r'(?:<Picture\s+(\d+)>|Picture\s+(\d+)|(\d+))', picture.strip(), re.I)
            picture = int(next((group for group in match.groups() if group is not None))) if match else None
        if type(picture) is not int or picture <= 0:
            raise ValueError('speech picture must be a positive integer')
        if pictures.get(actor_id) != picture:
            raise ValueError(f'speech Picture {picture} does not match actor {actor_id!r}')
        event['picture'] = picture
        for field in ('language', 'text'):
            if not isinstance(event[field], str) or not event[field].strip():
                raise ValueError(f'speech {field} must be non-empty')
        for field in ('actor_name', 'source_quote', 'addressee'):
            if field in event and event[field] is not None and not isinstance(event[field], str):
                raise ValueError(f'invalid speech {field}')
        if 'addressee_ids' in event:
            ids = event['addressee_ids']
            if not isinstance(ids, list) or any(not isinstance(item, str) or item not in characters for item in ids):
                raise ValueError(f"{event['event_id']}: invalid speech addressee_ids {ids!r}")
            if len(ids) != len(set(ids)) or actor_id in ids:
                raise ValueError(f"{event['event_id']}: duplicate or self speech addressee_ids {ids!r}")
        for field in ('start_s', 'end_s'):
            value = event[field]
            if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
                raise ValueError(f'invalid speech {field}')
            try:
                number = Decimal(str(value))
            except (InvalidOperation, ValueError) as exc:
                raise ValueError(f'invalid speech {field}') from exc
            if not number.is_finite():
                raise ValueError(f'invalid speech {field}')
            event[field] = str(number)
        start, end = Decimal(event['start_s']), Decimal(event['end_s'])
        if start >= end:
            raise ValueError('invalid speech interval')
        if (start_s is not None and start < start_s) or (end_s is not None and end > end_s):
            raise ValueError('speech interval is outside the take')
        events.append(event)
    return {**data, 'complete': complete, 'unresolved': list(unresolved), 'events': events}


def silent_speech_block():
    """The explicit contract for a take with no spoken line.

    A missing block is not the same statement as "this take has no speech", so
    the silent scene still carries a complete, empty, machine-readable contract.
    """
    return {'schema': SCHEMA, 'source': 'authorial_silent_contract',
            'complete': True, 'events': [], 'unresolved': []}


def has_structured_speech(prompt):
    """True when the prompt carries the authoritative structured block."""
    return _generated_block(prompt) is not None


def require_structured_speech(prompt, pictures, characters, *, take_start_s=None, take_end_s=None):
    """The active workflow: the structured block is the only speech authority.

    A missing block is reported as ``STRUCTURED_SPEECH_REQUIRED`` and an
    incomplete block as ``STRUCTURED_SPEECH_INCOMPLETE``.  Neither the speaker
    scanner nor the timing scanner is called on this path.
    """
    data = _generated_block(prompt)

    if data is None:
        raise ValueError(
            f'{REQUIRED}: Missing authoritative speech events')

    result = normalize_speech_block(
        data,
        pictures,
        characters,
        start_s=take_start_s,
        end_s=take_end_s,
    )

    if not result['complete']:
        detail = '; '.join(result['unresolved']) if result['unresolved'] else 'no reason recorded'
        raise ValueError(f'{INCOMPLETE}: {detail}')

    return {**result, 'source': result.get('source') or 'upstream_speech_block'}


def build_speech_block(prompt, names, pictures, characters, *, take_start_s=None, take_end_s=None,
                       require_structured=False):
    """Build the V4 speech block from the adapted storyboard.

    ``names`` is ``key -> display name``; ``pictures`` is ``key -> int``.
    The adapted storyboard is the authoritative source for the current edit.

    ``require_structured=True`` switches to the active workflow: the structured
    block must exist and be complete, and the legacy prose scanner is never
    reached.  The default stays ``False`` so archived storyboards keep importing.
    """
    existing = _generated_block(prompt)
    if require_structured:
        return require_structured_speech(prompt, pictures, characters,
                                         take_start_s=take_start_s, take_end_s=take_end_s)
    if existing is not None:
        existing.setdefault('source', 'upstream_speech_block')
        return normalize_speech_block(existing, pictures, characters,
                                      start_s=take_start_s, end_s=take_end_s)

    start = prompt.find('[TAKE PROMPT]')
    end = prompt.find('[CAMERA JSON]', start if start >= 0 else 0)
    region = prompt[start:end if end >= 0 else len(prompt)] if start >= 0 else prompt
    shots = list(_SHOT.finditer(region))
    shot_starts = [shot.start() for shot in shots]

    def paragraph_for(position):
        begin = max((value for value in shot_starts if value <= position), default=0)
        finish = min((value for value in shot_starts if value > position), default=len(region))
        return region[begin:finish], begin

    events = []
    unresolved = []
    matched = []
    for match in _SPEECH.finditer(region):
        matched.append((match.start(), match.end()))
        speaker = _speaker_key(match.group('speaker'), names, pictures, characters)
        paragraph, offset = paragraph_for(match.start())
        timing = _timing(paragraph, match, offset)
        line = _line_at(region, match.start())
        if speaker is None:
            unresolved.append(f'unresolved speaker: {line[:300]}')
            continue
        if timing is None:
            unresolved.append(f'missing or ambiguous timing: {line[:300]}')
            continue
        picture = pictures.get(speaker)
        if picture is None:
            unresolved.append(f'no Picture binding for speaker {speaker!r}: {line[:300]}')
            continue
        try:
            start_s, end_s = _seconds(timing[0]), _seconds(timing[1])
        except (InvalidOperation, ValueError):
            unresolved.append(f'invalid speech time: {line[:300]}')
            continue
        if start_s >= end_s:
            unresolved.append(f'invalid speech interval: {line[:300]}')
            continue
        events.append({
            'event_id': f'speech_{len(events) + 1:02d}',
            'actor_id': speaker,
            'actor_name': names.get(speaker, speaker),
            'picture': picture,
            'language': match.group('language').strip(),
            'start_s': f'{start_s:.3f}',
            'end_s': f'{end_s:.3f}',
            'text': match.group('text'),
            'source_quote': line,
        })

    says_count = len(tuple(_SAYS.finditer(region)))
    for found in _SAYS.finditer(region):
        if any(begin <= found.start() < finish for begin, finish in matched):
            continue
        unresolved.append(f'unrecognized speech line: {_line_at(region, found.start())[:300]}')

    # A recognised sentence that could not be resolved is already in
    # ``unresolved``; the count check also catches a speech verb with no quote.
    complete = not unresolved and len(events) == says_count
    return normalize_speech_block({
        'schema': SCHEMA,
        'source': 'adapted_storyboard',
        'complete': complete,
        'events': events,
        'unresolved': unresolved,
    }, pictures, characters, start_s=take_start_s, end_s=take_end_s)


def render_speech_block(data):
    return [OPEN, json.dumps(data, ensure_ascii=False, indent=2), CLOSE]
