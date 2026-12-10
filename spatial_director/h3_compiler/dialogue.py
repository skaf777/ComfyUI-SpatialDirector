"""Extract explicitly authored speech identities and timings without an LLM."""
from dataclasses import dataclass
from decimal import Decimal
import re
from .ir import CompileError, TakeFacts

_SPEECH = re.compile(
    r'''says\s+in\s+(?P<language>[A-Za-z][A-Za-z -]*?)'''
    r'''(?:\s*,\s*from\s+(?P<start>\d{2}:\d{2}\.\d{3})\s+to\s+(?P<end>\d{2}:\d{2}\.\d{3}))?'''
    r'''\s*:\s*["“](?P<text>[^"”]*)["”]''', re.I)
_PICTURE = re.compile(r'<Picture\s+(\d+)>')
_SHOT = re.compile(r'^Shot\s+\d+\s*\|', re.M | re.I)
_TIME_PAIR = r'(\d{2}:\d{2}\.\d{3})\s*[–-]\s*(\d{2}:\d{2}\.\d{3})'
_TIME_FROM_TO = re.compile(
    r'\bfrom\s+(\d{2}:\d{2}\.\d{3})\s+to\s+(\d{2}:\d{2}\.\d{3})', re.I)
_SAYS = re.compile(r'\bsays\s+in\s+', re.I)


@dataclass(frozen=True)
class AuthoredSpeech:
    actor_id: str
    picture: int
    language: str
    text: str
    start_s: Decimal
    end_s: Decimal
    source_quote: str | None = None


def _seconds(value):
    minutes, seconds = value.split(':')
    return Decimal(minutes) * 60 + Decimal(seconds)


def extract_authored_speech(facts: TakeFacts) -> tuple[AuthoredSpeech, ...]:
    if facts.speech_events is not None:
        if not facts.speech_complete:
            detail = '; '.join(facts.speech_unresolved) or 'incomplete structured speech block'
            raise CompileError(f'UNVERIFIED: structured speech block is incomplete: {detail}')
        return tuple(AuthoredSpeech(event.actor_id, event.picture, event.language, event.text,
                                    event.start_s, event.end_s, event.source_quote)
                     for event in facts.speech_events)
    source = facts.source_author_text
    shots = list(_SHOT.finditer(source))
    entities = {}
    for entity in facts.entities:
        if entity.kind == 'character' and entity.picture is not None:
            if entity.picture in entities:
                raise CompileError('ambiguous character picture binding')
            entities[entity.picture] = entity.source_id
    result = []
    matches = tuple(_SPEECH.finditer(source))
    if len(matches) != len(re.findall(r'\bsays\s+in\s+', source, re.I)):
        raise CompileError('UNVERIFIED: unrecognized authored speech format')
    for speech in matches:
        line_start = source.rfind('\n', 0, speech.start()) + 1
        prefix = source[line_start:speech.start()]
        pictures = list(_PICTURE.finditer(prefix))
        if not pictures:
            prefix = source[max(0, speech.start() - 300):speech.start()]
            pictures = list(_PICTURE.finditer(prefix))
        if not pictures:
            raise CompileError('UNVERIFIED: speech speaker Picture is missing or ambiguous')
        picture = int(pictures[-1][1])
        if picture not in entities:
            raise CompileError(f'unknown speech Picture {picture}')
        start_shot = next((shot.start() for shot in reversed(shots) if shot.start() < speech.start()), 0)
        end_shot = next((shot.start() for shot in shots if shot.start() > speech.end()), len(source))
        context = source[start_shot:end_shot]
        relative = speech.start() - start_shot
        before, after = context[:relative], context[speech.end() - start_shot:]
        candidates = []
        if speech['start'] and speech['end']:
            candidates.append((speech['start'], speech['end']))
        segment = before.rsplit('|', 1)[-1]
        for match in re.finditer(_TIME_PAIR + r'\s*:', segment):
            tail = segment[match.end():]
            if re.search(r'[.!?]\s', tail):
                continue
            candidates.append(match.groups())
        following = re.search(r'^\s*\(speech\s+' + _TIME_PAIR, after, re.I)
        if following:
            candidates.append(following.groups())
        earlier_speech_starts = [match.start() for match in _SAYS.finditer(before)]
        last_earlier_speech = earlier_speech_starts[-1] if earlier_speech_starts else -1
        for match in re.finditer(r'\b(?:speaks|speak)\s+between\s+(\d{2}:\d{2}\.\d{3})\s+and\s+(\d{2}:\d{2}\.\d{3})', before, re.I):
            candidates.append(match.groups())
        for match in re.finditer(r'\bBetween\s+(\d{2}:\d{2}\.\d{3})\s+and\s+(\d{2}:\d{2}\.\d{3})[^.\n]{0,100}\bspeaks\b', before, re.I):
            candidates.append(match.groups())
        from_to = [match for match in _TIME_FROM_TO.finditer(before)
                   if match.start() >= last_earlier_speech
                   and not re.search(r'[.!?]\s', before[match.end():])]
        if from_to:
            # The timing clause closest to the spoken line binds that line.
            candidates.append(from_to[-1].groups())
        times = {(_seconds(a), _seconds(b)) for a, b in candidates}
        if len(times) != 1:
            raise CompileError(f'UNVERIFIED: speech timing for Picture {picture} is missing or ambiguous')
        start, end = times.pop()
        if start >= end or start < facts.shots[0].start_s or end > facts.shots[-1].end_s:
            raise CompileError('speech interval is outside the take')
        result.append(AuthoredSpeech(entities[picture], picture, speech['language'], speech['text'], start, end))
    return tuple(result)
