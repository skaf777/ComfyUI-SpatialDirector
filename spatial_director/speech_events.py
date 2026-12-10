"""Serialize adapted-storyboard speech into the machine-readable V4 block.

The V4 serializer is the first deterministic layer that sees the adapted
storyboard.  It records every explicit speech sentence it can resolve as JSON,
with the source quote and provenance.  The H3 compiler then reads that block
instead of rediscovering speaker, language and timing from arbitrary prose.

The block is optional for backward compatibility: old V4 packages have no
block and the H3 compiler keeps its legacy prose fallback.  A package with an
incomplete block is marked ``complete: false``; the H3 compiler fails closed
with the unresolved lines instead of silently dropping speech.
"""
from decimal import Decimal, InvalidOperation
import json
import re

SCHEMA = 'spatialdirector.speech/1'
OPEN = '[SPEECH EVENTS]'
CLOSE = '[/SPEECH EVENTS]'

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
        return None
    block_end = start.end() + close.end()
    try:
        data = json.loads(prompt[start.end():start.end() + close.start()].strip())
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or data.get('schema') != SCHEMA:
        return None
    if not isinstance(data.get('events'), list):
        return None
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


def build_speech_block(prompt, names, pictures, characters):
    """Build the V4 speech block from the adapted storyboard.

    ``names`` is ``key -> display name``; ``pictures`` is ``key -> int``.
    The adapted storyboard is the authoritative source for the current edit.
    """
    existing = _generated_block(prompt)
    if existing is not None:
        existing.setdefault('source', 'upstream_speech_block')
        existing.setdefault('complete', True)
        existing.setdefault('unresolved', [])
        return existing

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
    return {
        'schema': SCHEMA,
        'source': 'adapted_storyboard',
        'complete': complete,
        'events': events,
        'unresolved': unresolved,
    }


def render_speech_block(data):
    return [OPEN, json.dumps(data, ensure_ascii=False, indent=2), CLOSE]
