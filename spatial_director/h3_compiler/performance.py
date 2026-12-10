"""Validate structured performance at the compiler boundary."""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
import re
from .dialogue import extract_authored_speech
from .ir import CompileError, TakeFacts


@dataclass(frozen=True)
class PerformanceIR:
    labels: tuple[tuple[str, str], ...]
    appearances: tuple[tuple[str, str, str], ...]
    environment: str
    events: tuple
    dialogue: tuple


@dataclass(frozen=True)
class PerformanceEvent:
    actor_id: str
    shot_id: str
    start_s: Decimal
    end_s: Decimal
    time_basis: str
    kind: str
    action: str
    target_id: str | None
    sequence: int | None


def _fields(value, required, optional=()):
    if not isinstance(value, dict):
        raise CompileError('performance entry must be an object')
    missing = set(required) - value.keys()
    extra = value.keys() - set(required) - set(optional)
    if missing or extra:
        raise CompileError(f'performance fields: missing {sorted(missing)}, unknown {sorted(extra)}')


def _string(value, field):
    if not isinstance(value, str) or not value.strip():
        raise CompileError(f'{field} must be a non-empty string')
    return value


def _normalized(text):
    return text.replace('\r\n', '\n').replace('\r', '\n').translate(str.maketrans('“”‘’', '""\'\''))


def _quote(quote, source):
    _string(quote, 'source_quote')
    if _normalized(quote) not in _normalized(source):
        raise CompileError('source_quote is not present in the author text')


def validate_dialogue(entries, facts):
    if not isinstance(entries, list):
        raise CompileError('dialogue must be an array')
    found = []
    for item in entries:
        _fields(item, ('actor_id', 'start_s', 'end_s', 'language', 'text', 'delivery', 'source_quote'))
        _quote(item['source_quote'], facts.source_author_text)
        for field in ('actor_id', 'language', 'text'):
            _string(item[field], field)
        if not isinstance(item['delivery'], str):
            raise CompileError('delivery must be a string')
        try:
            start, end = Decimal(item['start_s']), Decimal(item['end_s'])
            if not start.is_finite() or not end.is_finite():
                raise InvalidOperation
        except (InvalidOperation, TypeError, ValueError) as exc:
            raise CompileError('invalid speech time') from exc
        found.append((item['actor_id'], item['language'], item['text'], start, end))
    expected = [(s.actor_id, s.language, s.text, s.start_s, s.end_s)
                for s in extract_authored_speech(facts)]
    if sorted(found) != sorted(expected):
        raise CompileError('dialogue differs from authored speaker, text, language or timing')
    return tuple(found)


def _validate_event_boundaries(entries, facts, allow_other=False):
    ids = {e.source_id for e in facts.entities}
    actors = {e.source_id for e in facts.entities if e.kind == 'character'}
    shots = {shot.id: shot for shot in facts.shots}
    for event in entries:
        _fields(event, ('actor_id', 'shot_id', 'start_s', 'end_s', 'time_basis',
                        'kind', 'target_id', 'action', 'source_quote'), ('sequence',))
        if event['actor_id'] not in actors or event['target_id'] is not None and event['target_id'] not in ids:
            raise CompileError('event references unknown actor or target')
        if event['shot_id'] not in shots:
            raise CompileError('event references unknown shot')
        if event['kind'] not in ('gaze', 'expression', 'gesture', 'contact', 'breath', 'other_performance'):
            raise CompileError('unsupported event kind')
        if event['time_basis'] not in ('exact', 'within_shot'):
            raise CompileError('unsupported event time basis')
        if 'sequence' in event and (type(event['sequence']) is not int or event['sequence'] < 0):
            raise CompileError('invalid event sequence')
        try:
            start, end = Decimal(event['start_s']), Decimal(event['end_s'])
            if not start.is_finite() or not end.is_finite():
                raise InvalidOperation
        except (InvalidOperation, TypeError, ValueError) as exc:
            raise CompileError('invalid event time') from exc
        shot = shots[event['shot_id']]
        if not shot.start_s <= start < end <= shot.end_s:
            raise CompileError('event interval is outside its resolved shot')
        _quote(event['source_quote'], facts.source_author_text)
        _string(event['action'], 'action')
        if event['kind'] == 'other_performance' and not allow_other:
            raise CompileError('UNVERIFIED: other_performance requires manual review of resolved motion')


def _controlled_events(entries, facts):
    """Produce only recognized non-spatial actions; never insert model prose."""
    output = []
    actors = {entity.source_id: entity for entity in facts.entities if entity.kind == 'character'}
    for event in entries:
        action = event['action'].strip().lower()
        quote = _normalized(event['source_quote']).lower()
        actor = actors[event['actor_id']]
        named = re.search(r'(?<!\w)' + re.escape(actor.name.lower()) + r'(?!\w)', quote)
        pictured = actor.picture is not None and f'<picture {actor.picture}>' in quote
        if not named and not pictured:
            raise CompileError('UNVERIFIED: controlled performance action grammar is incomplete (actor attribution)')
        kind = event['kind']
        if kind == 'expression' and event['target_id'] is None:
            words = re.fullmatch(r'(quiet|unreadable|resolute|thoughtful)(?: and (quiet|unreadable|resolute|thoughtful))?', action)
            if words and all(word in quote for word in words.groups() if word):
                realized = f"has a {action} expression"
            else:
                raise CompileError('UNVERIFIED: controlled performance action grammar is incomplete')
        elif kind == 'gesture' and event['target_id'] is None:
            if (re.fullmatch(r'hands (?:remain|stay) at (?:her|his|their) sides', action)
                    and re.search(r'hands\s+(?:remain\s+|stay\s+)?at\s+(?:her|his|their)\s+sides', quote)):
                realized = 'keeps their hands at their sides'
            elif (re.fullmatch(r'hands (?:remain|stay) folded', action)
                  and re.search(r'hands\s+(?:remain|stay|still)\s+folded', quote)):
                realized = 'keeps their hands folded'
            else:
                raise CompileError('UNVERIFIED: controlled performance action grammar is incomplete')
        else:
            raise CompileError('UNVERIFIED: controlled performance action grammar is incomplete')
        output.append(PerformanceEvent(event['actor_id'], event['shot_id'], Decimal(event['start_s']),
                                       Decimal(event['end_s']), event['time_basis'], kind, realized,
                                       event['target_id'], event.get('sequence')))
    return tuple(output)


def validate_performance(raw_json: str, facts: TakeFacts) -> PerformanceIR:
    try:
        data = json.loads(raw_json)
    except (json.JSONDecodeError, TypeError) as exc:
        raise CompileError('performance must be valid JSON') from exc
    _fields(data, ('schema', 'appearance', 'labels', 'environment', 'events', 'dialogue', 'soundscape', 'music'))
    if data['schema'] != 'spatialdirector.h3.performance/1':
        raise CompileError('unsupported performance schema')
    for key in ('appearance', 'labels', 'events', 'dialogue'):
        if not isinstance(data[key], list):
            raise CompileError(f'{key} must be an array')
    ids = {entity.source_id for entity in facts.entities}
    character_ids = {entity.source_id for entity in facts.entities if entity.kind == 'character'}
    labels = []
    for item in data['labels']:
        _fields(item, ('entity_id', 'english_name'))
        if item['entity_id'] not in ids:
            raise CompileError('label references unknown entity')
        labels.append((item['entity_id'], _string(item['english_name'], 'english_name')))
    if len({item[0] for item in labels}) != len(labels):
        raise CompileError('duplicate label entity')
    appearance = []
    for item in data['appearance']:
        _fields(item, ('entity_id', 'description', 'pronoun', 'source_quote'))
        if item['entity_id'] not in character_ids:
            raise CompileError('appearance references unknown character')
        if item['pronoun'] not in ('she', 'he', 'they'):
            raise CompileError('invalid pronoun')
        _quote(item['source_quote'], facts.source_author_text)
        appearance.append((item['entity_id'], _string(item['description'], 'description'), item['pronoun']))
    if len({item[0] for item in appearance}) != len(appearance):
        raise CompileError('duplicate appearance entity')
    environment = data['environment']
    if environment is not None:
        _fields(environment, ('description', 'source_quote'), ('additional_source_quotes',))
        _quote(environment['source_quote'], facts.source_author_text)
        extra_quotes = environment.get('additional_source_quotes', [])
        if not isinstance(extra_quotes, list):
            raise CompileError('additional_source_quotes must be an array')
        for quote in extra_quotes:
            _quote(quote, facts.source_author_text)
        description = _string(environment['description'], 'description')
    else:
        description = ''
    dialogue = validate_dialogue(data['dialogue'], facts)
    if data['events']:
        _validate_event_boundaries(data['events'], facts)
    events = _controlled_events(data['events'], facts)
    if data['soundscape'] is not None or data['music'] is not None:
        raise CompileError('UNVERIFIED: soundscape and music validation is incomplete')
    # Free prose and arbitrary lexical substitutions need additional evidence;
    # they cannot be treated as spatially safe just because a quote is present.
    if appearance or description or labels:
        raise CompileError('UNVERIFIED: appearance, environment and label validation is incomplete')
    return PerformanceIR(tuple(labels), tuple(appearance), description, events, dialogue)


@dataclass(frozen=True)
class CandidatePerformance:
    """Author performance ready for prose assembly.

    Evidence is checked exactly as in the strict path.  The difference is that
    free-form actions and appearance text are admitted for the experimental
    candidate instead of being rejected as incomplete grammar; every admitted
    action keeps its source quote and is marked for review in the trace.
    """

    labels: tuple[tuple[str, str], ...]
    appearances: tuple[dict, ...]
    environment: dict | None
    events: tuple[dict, ...]
    dialogue: tuple
    soundscape: str | None
    music: str | None
    manual_review: tuple[str, ...]


def validate_candidate_performance(raw_json: str, facts: TakeFacts) -> CandidatePerformance:
    try:
        data = json.loads(raw_json)
    except (json.JSONDecodeError, TypeError) as exc:
        raise CompileError('performance must be valid JSON') from exc
    _fields(data, ('schema', 'appearance', 'labels', 'environment', 'events', 'dialogue',
                   'soundscape', 'music'))
    if data['schema'] != 'spatialdirector.h3.performance/1':
        raise CompileError('unsupported performance schema')
    for key in ('appearance', 'labels', 'events', 'dialogue'):
        if not isinstance(data[key], list):
            raise CompileError(f'{key} must be an array')
    ids = {entity.source_id for entity in facts.entities}
    characters = {entity.source_id for entity in facts.entities if entity.kind == 'character'}
    labels = []
    for item in data['labels']:
        _fields(item, ('entity_id', 'english_name'))
        if item['entity_id'] not in ids:
            raise CompileError('label references unknown entity')
        labels.append((item['entity_id'], _string(item['english_name'], 'english_name')))
    if len({item[0] for item in labels}) != len(labels):
        raise CompileError('duplicate label entity')
    appearances = []
    for item in data['appearance']:
        _fields(item, ('entity_id', 'description', 'pronoun', 'source_quote'))
        if item['entity_id'] not in characters:
            raise CompileError('appearance references unknown character')
        if item['pronoun'] not in ('she', 'he', 'they'):
            raise CompileError('invalid pronoun')
        _quote(item['source_quote'], facts.source_author_text)
        _string(item['description'], 'description')
        appearances.append(item)
    if len({item['entity_id'] for item in appearances}) != len(appearances):
        raise CompileError('duplicate appearance entity')
    environment = data['environment']
    if environment is not None:
        _fields(environment, ('description', 'source_quote'), ('additional_source_quotes',))
        _quote(environment['source_quote'], facts.source_author_text)
        extra_quotes = environment.get('additional_source_quotes', [])
        if not isinstance(extra_quotes, list):
            raise CompileError('additional_source_quotes must be an array')
        for quote in extra_quotes:
            _quote(quote, facts.source_author_text)
        _string(environment['description'], 'description')
    dialogue = validate_dialogue(data['dialogue'], facts)
    for key in ('soundscape', 'music'):
        if data[key] is not None and not isinstance(data[key], str):
            raise CompileError(f'{key} must be a string or null')
    _validate_event_boundaries(data['events'], facts, allow_other=True)
    review = tuple(f"other_performance action {item['action']!r} requires manual review of "
                   f"resolved motion" for item in data['events'] if item['kind'] == 'other_performance')
    return CandidatePerformance(tuple(labels), tuple(appearances), environment,
                                tuple(data['events']), dialogue,
                                data['soundscape'], data['music'], review)
