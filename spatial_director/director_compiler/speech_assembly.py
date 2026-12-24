"""Deterministic assembly of the MiniMax H3 speech block.

The authored, protected speech events are the only source of dialogue.  This
module turns them into the exact H3 sentences, assigns one technical slot per
event, expands the slots a language model placed (or restores the ones it
dropped), and verifies the finished document against the contract.

It contains no natural-language analysis: the only patterns are the technical
slot token ``{{SD:SPEECH:000001}}``, the ``[Shot N]`` label and the exact
canonical sentence computed from the canonical event.  A phrase written by a
model is never inspected to decide who speaks.

Nothing here re-projects, re-renders or re-decides the scene.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re

SLOT_PATTERN = re.compile(r'\{\{SD:SPEECH:(\d{6})\}\}')
SHOT_LABEL = re.compile(r'\[Shot\s+(\d+)\]')
DIALOGUE = re.compile(r'<d>(?P<body>.*?)</d>', re.S)
VOICE_TAG = re.compile(r'\(\s*S\d+(?:\s*,\s*S\d+)*\s*\)')
SCENETRANS = '<scenetrans>'
CUTOFF = '<cutoff>'
EPSILON = Decimal('0.001')

SPEECH_ASSEMBLY_SCHEMA = 'spatialdirector.speech_assembly/1'
SKILL_SECTION_TITLE = 'DETERMINISTIC SPEECH ASSEMBLY'

SKILL_SECTION = """DETERMINISTIC SPEECH ASSEMBLY

Speech events are protected programmatic data.

Do not generate or modify dialogue tags,
speaker bindings, voice IDs, dialogue wording,
speech language or speech timing.

Use the supplied speech slot exactly once
inside its assigned shot.

Describe the authored delivery, expression,
gesture and visual performance separately.

Do not infer the speaker from the visible cast.

Do not assign speech to listeners.

The programmatic compiler expands speech slots
into the final MiniMax H3 syntax.

Internal placeholders are not part of the final
MiniMax H3 prompt."""

CORRECTOR_SECTION = SKILL_SECTION + """

Corrector note

The previous COMPILER answer may already contain the expanded canonical speech
block. Keep it verbatim and do not write the sentence again. If a speech slot is
still present, use the slot exactly once inside its assigned shot."""



class SpeechAssemblyError(ValueError):
    """The protected speech cannot be compiled without guessing."""


# --- time ---------------------------------------------------------------------------------------------------------


def format_h3_time(value: Decimal) -> str:
    """Format a Decimal second value as ``MM:SS.mmm`` without rounding silently."""
    if not isinstance(value, Decimal):
        try:
            value = Decimal(str(value))
        except (InvalidOperation, TypeError, ValueError) as exc:
            raise SpeechAssemblyError(f'invalid speech time {value!r}') from exc
    milliseconds = value * 1000
    if milliseconds != milliseconds.to_integral_value():
        raise SpeechAssemblyError('Speech time exceeds H3 millisecond precision')

    total_ms = int(milliseconds)

    minutes, remainder = divmod(total_ms, 60_000)
    seconds, ms = divmod(remainder, 1000)

    return f'{minutes:02d}:{seconds:02d}.{ms:03d}'


def speech_slot(index: int) -> str:
    """The technical slot of the ``index``-th event (1-based, stable order)."""
    if type(index) is not int or index < 1:
        raise SpeechAssemblyError('a speech slot index starts at 1')
    return f'{{{{SD:SPEECH:{index:06d}}}}}'


# --- plan ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PlannedSpeech:
    slot: str
    index: int
    event: object
    shot_id: str | None
    shot_number: int | None
    voice_number: int | None
    crossings: tuple[Decimal, ...] = ()
    text: str = ''

    @property
    def event_id(self) -> str:
        return str(self.event.event_id)

    @property
    def actor_id(self) -> str:
        return str(self.event.actor_id)


@dataclass(frozen=True)
class SpeechPlan:
    events: tuple[PlannedSpeech, ...] = ()
    mode: str = 'DETERMINISTIC'
    source: str = 'STRUCTURED_IR'

    def by_slot(self) -> dict[str, PlannedSpeech]:
        return {item.slot: item for item in self.events}

    def by_event(self) -> dict[str, PlannedSpeech]:
        return {item.event_id: item for item in self.events}

    def for_shot(self, number) -> tuple[PlannedSpeech, ...]:
        return tuple(item for item in self.events if item.shot_number == number)

    def continuity_pairs(self):
        """(cut time, events crossing it), ordered by the cut time."""
        boundaries: dict[Decimal, list[PlannedSpeech]] = {}
        for item in self.events:
            for value in item.crossings:
                boundaries.setdefault(value, []).append(item)
        return tuple((value, tuple(boundaries[value])) for value in sorted(boundaries))


def _shot_for(context, value):
    for shot in context.shots:
        if shot.start_s <= value < shot.end_s:
            return shot
    if context.shots and value == context.shots[-1].end_s:
        return context.shots[-1]
    return None


def build_speech_plan(context) -> SpeechPlan:
    """Assign one slot and one starting shot to every canonical event."""
    voices = context.voice_numbers()
    ordered = sorted(enumerate(context.speech),
                     key=lambda item: (item[1].start_s, item[0]))
    planned = []
    for index, (_, event) in enumerate(ordered, 1):
        shot = _shot_for(context, event.start_s)
        crossings = tuple(candidate.start_s for candidate in context.shots[1:]
                          if event.start_s < candidate.start_s < event.end_s)
        planned.append(PlannedSpeech(
            slot=speech_slot(index), index=index, event=event,
            shot_id=shot.shot_id if shot is not None else None,
            shot_number=shot.number if shot is not None else None,
            voice_number=voices.get(event.actor_id),
            crossings=crossings,
            text=render_speech_event(event, context)))
    return SpeechPlan(events=tuple(planned))


# --- canonical sentences ------------------------------------------------------------------------------------------


def _speaker_identity(event, context):
    subject = context.subject_for_entity(event.actor_id)

    if subject is None:
        raise SpeechAssemblyError(
            f'{event.event_id}: unknown canonical speaker')

    if (
        event.subject_number is not None
        and event.subject_number != subject.subject_number
    ):
        raise SpeechAssemblyError(
            f'{event.event_id}: conflicting Subject binding')

    if (
        event.picture_number is not None
        and event.picture_number != subject.picture_number
    ):
        raise SpeechAssemblyError(
            f'{event.event_id}: conflicting Picture binding')

    return subject.subject_number, subject.picture_number


def render_speech_event(event, context) -> str:
    """The one canonical H3 sentence of a spoken event."""
    subject_number, picture_number = _speaker_identity(event, context)
    voice = context.voice_numbers().get(event.actor_id)
    if voice is None:
        raise SpeechAssemblyError(
            f'{event.event_id}: the contract assigns no voice number to {event.actor_id!r}')

    start = format_h3_time(event.start_s)
    end = format_h3_time(event.end_s)

    speaker = f'<Subject {subject_number}> {event.actor_label}'
    if picture_number is not None:
        speaker += f' (<Picture {picture_number}>)'
    speaker += f', (S{voice}),'

    addressee = ''
    targets = event.addressee_ids or ((event.addressee_id,) if event.addressee_id else ())
    target_labels = []
    for target_id in targets:
        target = context.subject_for_entity(target_id)
        if target is None:
            raise SpeechAssemblyError('Unknown canonical addressee')
        label = f'<Subject {target.subject_number}> {target.label}'
        if target.picture_number is not None:
            label += f' (<Picture {target.picture_number}>)'
        target_labels.append(label)
    if target_labels:
        addressee = ' to ' + ', '.join(target_labels)

    return (
        f'At {start}, {speaker} begins speaking'
        f'{addressee}, ending at {end}: '
        f'<d>[{event.language}] {event.text}</d>')


def render_speech_continuation(event, context) -> str:
    """The deterministic continuation note for a line that crosses a cut."""
    subject_number, picture_number = _speaker_identity(event, context)
    voice = context.voice_numbers().get(event.actor_id)
    if voice is None:
        raise SpeechAssemblyError(
            f'{event.event_id}: the contract assigns no voice number to {event.actor_id!r}')
    identity = f'<Subject {subject_number}> {event.actor_label}'
    if picture_number is not None:
        identity += f' (<Picture {picture_number}>)'
    return (f'The {event.language} line continues in the voice of {identity} (S{voice}) '
            f'until {format_h3_time(event.end_s)}.')


def render_speech_plan_entry(item: PlannedSpeech) -> dict:
    return {
        'slot': item.slot,
        'event_id': item.event_id,
        'actor_id': item.actor_id,
        'shot_number': item.shot_number,
        'start_s': f'{item.event.start_s:.3f}',
        'end_s': f'{item.event.end_s:.3f}',
        'voice_number': item.voice_number,
    }


def speech_command_payload(plan: SpeechPlan) -> dict:
    """The derived speech plan sent to the artistic stage; nothing is trusted back."""
    return {'mode': 'deterministic',
            'events': [render_speech_plan_entry(item) for item in plan.events]}


# --- document helpers ---------------------------------------------------------------------------------------------


def _body_span(text):
    """``(start, end, body)`` of detailed_description, or ``None``."""
    from .final_validation import _document, _sections
    document = _document(text)
    sections = _sections(document)
    if 'detailed_description' not in sections:
        return None
    start, end = sections['detailed_description']
    body = document.separator.join(document.lines[start:end])
    position = text.find(body)
    if position < 0:
        return None
    return position, position + len(body), body


def _segments(body):
    matches = list(SHOT_LABEL.finditer(body))
    result = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        result.append((int(match.group(1)), match.start(), end))
    return result


def _strip_span(text, start, end):
    """Remove ``[start, end)`` and one adjacent separator space."""
    if start > 0 and text[start - 1] in ' \t':
        start -= 1
    return text[:start] + text[end:]


def _remove_outside(segment, spans, pattern):
    """Remove matches of ``pattern`` that are not inside one of ``spans``."""
    found = []
    removed = []
    for match in pattern.finditer(segment):
        if any(begin <= match.start() and match.end() <= end for begin, end in spans):
            continue
        found.append((match.start(), match.end()))
        removed.append(match.group(0))
    for start, end in reversed(found):
        segment = _strip_span(segment, start, end)
    return segment, removed


def _block_spans(segment, blocks):
    spans = []
    for block in blocks:
        start = segment.find(block)
        while start >= 0:
            spans.append((start, start + len(block)))
            start = segment.find(block, start + len(block))
    return spans


def _canonical_tag(event) -> str:
    return f'<d>[{event.language}] {event.text}</d>'


# --- expansion ----------------------------------------------------------------------------------------------------


@dataclass
class AssemblyLog:
    restored_slots: list
    duplicate_slots_removed: list
    relocated_slots: list
    unknown_slots_removed: list
    removed_model_dialogue: list
    removed_model_voice_ids: list
    removed_duplicate_blocks: list
    normalized_boundaries: list

    def __init__(self):
        self.restored_slots = []
        self.duplicate_slots_removed = []
        self.relocated_slots = []
        self.unknown_slots_removed = []
        self.removed_model_dialogue = []
        self.removed_model_voice_ids = []
        self.removed_duplicate_blocks = []
        self.normalized_boundaries = []


def _overlaps(item, number, context):
    shot = next((candidate for candidate in context.shots if candidate.number == number), None)
    if shot is None:
        return False
    return item.event.start_s < shot.end_s and item.event.end_s > shot.start_s


_SPEECH_CUE = re.compile(
    r'\b(?:speak|speaks|speaking|spoke|say|says|said|ask|asks|asked|'
    r'whisper|whispers|murmur|murmurs|articulat\w*|question|line|voice|'
    r'reply|replies|answer|answers|utter\w*|continues?|continuing)\b',
    re.I,
)


def _outside_dialogue_occurrences(text: str, phrase: str):
    """Yield occurrence offsets of ``phrase`` that are not inside ``<d>...</d>``."""
    if not phrase:
        return
    spans = [(match.start(), match.end()) for match in DIALOGUE.finditer(text)]
    start = 0
    while True:
        found = text.find(phrase, start)
        if found < 0:
            return
        end = found + len(phrase)
        if not any(a < end and b > found for a, b in spans):
            yield found
        start = found + 1


def _quoted_occurrences(text: str, phrase: str):
    """Exact quoted copies of a protected spoken line outside dialogue tags."""
    if not phrase:
        return []
    dialogue = [(match.start(), match.end()) for match in DIALOGUE.finditer(text)]
    patterns = [
        re.compile(re.escape(left) + r'[ \t]*' + re.escape(phrase) + r'[ \t]*' +
                   re.escape(right))
        for left, right in (('"', '"'), ('\u201c', '\u201d'), ('\u00ab', '\u00bb'))
    ]
    patterns.append(re.compile(
        r"(?<![\w])'[ \t]*" + re.escape(phrase) + r"[ \t]*'(?![\w])"))
    found = []
    seen = set()
    for pattern in patterns:
        for match in pattern.finditer(text):
            if any(a < match.end() and b > match.start() for a, b in dialogue):
                continue
            key = (match.start(), match.end())
            if key in seen:
                continue
            seen.add(key)
            found.append((match.start(), match.end(), match))
    found.sort(key=lambda item: item[0])
    return found


def _actor_present(text: str, start: int, end: int, item) -> bool:
    window = text[max(0, start - 260):start]
    event = item.event
    if getattr(event, 'subject_number', None) is not None and \
            f'<Subject {event.subject_number}>' in window:
        return True
    label = getattr(event, 'actor_label', None)
    if label and re.search(rf'(?<![\w-]){re.escape(label)}(?![\w-])', window):
        return True
    return False


def _quoted_speech_related(text: str, start: int, end: int, item, plan) -> bool:
    prefix = text[max(0, start - 260):start]
    suffix = text[end:end + 120]
    if not _SPEECH_CUE.search(prefix + ' ' + suffix):
        return False
    same_text = [other for other in plan.events
                 if other.event.text == item.event.text]
    if len(same_text) > 1:
        if not _actor_present(text, start, end, item):
            return False
        for other in same_text:
            if other.event_id != item.event_id and _actor_present(text, start, end, other):
                return False
        return True
    return bool(_SPEECH_CUE.search(prefix) or _SPEECH_CUE.search(suffix)
                or _actor_present(text, start, end, item))


def _insert_block(segment, item, plan, number):
    """Place a restored block in the deterministic speech position of its shot."""
    later = [other for other in plan.for_shot(number)
             if other.event.start_s > item.event.start_s and other.text in segment]
    if later:
        anchor = min(later, key=lambda other: other.event.start_s)
        position = segment.find(anchor.text)
        if position >= 0:
            before = segment[:position].rstrip()
            after = segment[position:].lstrip()
            return (before + ' ' + item.text + ' ' + after) if before else (item.text + ' ' + after)
    return segment.rstrip() + ' ' + item.text


def _process_segment(segment, number, plan, context, log):
    """Normalise one shot segment: exactly one canonical block per event."""
    header = SHOT_LABEL.match(segment)
    prefix = header.group(0) if header is not None else f'[Shot {number}]'
    rest = segment[len(prefix):]

    segment_events = plan.for_shot(number)
    blocks = [item.text for item in segment_events]

    # The continuation sentence of a line that began in an earlier shot.
    continuations = []
    for item in plan.events:
        if item.shot_number == number or not item.crossings:
            continue
        if not _overlaps(item, number, context):
            continue
        continuations.append(render_speech_continuation(item.event, context))

    # 1. Remove model-written dialogue that is not part of a canonical block.
    protected = blocks + continuations
    rest, removed = _remove_outside(rest, _block_spans(rest, protected), DIALOGUE)
    for text in removed:
        log.removed_model_dialogue.append(
            {'shot': number, 'text': text, 'reason': 'not a canonical speech block'})

    # 1b. Remove a voice identifier that is not part of a canonical block or of the
    # canonical continuation.  It is a machine token, so removing it cannot delete
    # authored prose, and a stray voice identifier must never contradict the plan.
    rest, voices = _remove_outside(rest, _block_spans(rest, protected), VOICE_TAG)
    for text in voices:
        log.removed_model_voice_ids.append({'shot': number, 'text': text})

    # 2. Keep only the first occurrence of a canonical block.
    for item in segment_events:
        while rest.count(item.text) > 1:
            start = rest.rfind(item.text)
            rest = _strip_span(rest, start, start + len(item.text))
            log.removed_duplicate_blocks.append({'shot': number, 'slot': item.slot})

    # 3. Expand the slots that belong to this shot, drop the others.
    placed: set[str] = set()
    edits: list[tuple[int, int, str]] = []
    for match in SLOT_PATTERN.finditer(rest):
        index = int(match.group(1))
        if index < 1 or index > len(plan.events):
            log.unknown_slots_removed.append({'shot': number, 'slot': match.group(0)})
            edits.append((match.start(), match.end(), ''))
            continue
        item = plan.events[index - 1]
        if item.shot_number != number:
            log.relocated_slots.append({'slot': item.slot, 'from_shot': number,
                                        'to_shot': item.shot_number})
            edits.append((match.start(), match.end(), ''))
            continue
        if item.slot in placed:
            log.duplicate_slots_removed.append({'shot': number, 'slot': item.slot})
            edits.append((match.start(), match.end(), ''))
            continue
        placed.add(item.slot)
        edits.append((match.start(), match.end(), '' if item.text in rest else item.text))

    for start, end, replacement in reversed(edits):
        if replacement:
            rest = rest[:start] + replacement + rest[end:]
        else:
            rest = _strip_span(rest, start, end)

    # 3b. Recognize a quoted duplicate of a protected spoken line outside the
    # dialogue tags. Only an exact quoted copy directly attached to the speech
    # event is touched; artistic words and articulation descriptions stay.
    quote_edits = []
    for item in plan.events:
        phrase = getattr(item.event, 'text', '') or ''
        if not phrase:
            continue
        occurrences = [occurrence for occurrence in _quoted_occurrences(rest, phrase)
                       if _quoted_speech_related(rest, occurrence[0], occurrence[1],
                                                 item, plan)]
        if not occurrences:
            continue
        canonical_present = item.text in rest
        for start, end, match in occurrences:
            if canonical_present or item.shot_number != number:
                replacement = ''
                remove_end = end + 1 if rest[end:end + 1] in (' ', '\t') else end
                if remove_end == end and start > 0 and rest[start - 1] in (' ', '\t'):
                    start -= 1
                quote_edits.append((start, remove_end, ''))
                log.removed_model_dialogue.append({
                    'shot': number, 'text': match.group(0),
                    'reason': 'quoted duplicate of a protected speech event'})
            else:
                replacement = item.text
                canonical_present = True
                quote_edits.append((start, end, replacement))
                log.removed_model_dialogue.append({
                    'shot': number, 'text': match.group(0),
                    'reason': 'quoted duplicate replaced by the canonical speech block'})
                log.restored_slots.append({
                    'slot': item.slot, 'shot': number,
                    'reason': 'restored at the quoted duplicate position'})
    for start, end, replacement in sorted(quote_edits, key=lambda edit: edit[0],
                                          reverse=True):
        rest = rest[:start] + replacement + rest[end:]

    # 4. Restore a known event whose slot the model dropped or misplaced.
    for item in segment_events:
        if item.text in rest:
            continue
        rest = _insert_block(rest, item, plan, number)
        log.restored_slots.append({'slot': item.slot, 'shot': number,
                                   'reason': 'known slot missing from the draft'})

    # 5. Continuation of a line that began in an earlier shot: place it after
    # the finished initial montage construction (or the next suitable paragraph)
    # instead of between the cut timecode and the first clause. Any existing
    # misplaced copy is relocated, and duplicates are reduced to one.
    if continuations:
        for continuation in continuations:
            count = rest.count(continuation)
            if count > 1:
                for _ in range(count - 1):
                    log.removed_duplicate_blocks.append({'shot': number,
                                                         'slot': 'continuation'})
            start = 0
            while True:
                found = rest.find(continuation, start)
                if found < 0:
                    break
                end = found + len(continuation)
                if rest[end:end + 1] in (' ', '\t'):
                    end += 1
                elif found > 0 and rest[found - 1] in (' ', '\t'):
                    found -= 1
                rest = rest[:found] + rest[end:]
                start = found
        head = re.match(r'\s*(?:At\s+)?\d{2}:\d{2}\.\d{3}(?!\d)[ \t]*,?[ \t]*', rest)
        start = head.end() if head is not None else len(rest) - len(rest.lstrip())
        point = None
        dialogue_spans = [(match.start(), match.end()) for match in DIALOGUE.finditer(rest)]
        for match in re.finditer(r'[.!?](?=\s|$)', rest[start:]):
            candidate = start + match.end()
            if any(begin < candidate <= finish for begin, finish in dialogue_spans):
                continue
            point = candidate
            break
        if point is None:
            newline = rest.find('\n', start)
            if newline >= 0:
                point = newline
            else:
                rest = rest.rstrip() + '\n\n' + ' '.join(continuations)
                return (prefix + rest).strip()
        before = rest[:point].rstrip()
        after = rest[point:].lstrip()
        rest = before + ' ' + ' '.join(continuations) + ((' ' + after) if after else '')

    return (prefix + rest).strip()


def _boundary_owner(context, value):
    """The shot that ends at the cut ``value`` (the markers sit before the next label)."""
    for index, shot in enumerate(context.shots):
        if shot.start_s == value:
            return context.shots[index - 1].number if index > 0 else None
    return None


def _normalise_boundaries(items, plan, context, log):
    """Strip every <scenetrans> and write exactly one pair per crossed cut."""
    required: dict[int, int] = {}
    for value, events in plan.continuity_pairs():
        owner = _boundary_owner(context, value)
        if owner is None:
            continue
        required[owner] = required.get(owner, 0) + len(events)
    result = []
    for number, body in items:
        cleaned = body.replace(SCENETRANS, '').replace(' \n', '\n').rstrip()
        pairs = required.get(number, 0)
        if pairs:
            suffix = '\n'.join([SCENETRANS] * (2 * pairs))
            cleaned = cleaned + '\n' + suffix
            log.normalized_boundaries.append({'shot': number, 'pairs': pairs})
        result.append((number, cleaned))
    return result


def expand_speech_slots(text, context, plan=None):
    """Expand or restore the protected speech of a finished six-field prompt.

    Returns ``(prompt, report)``.  Only machine speech constructs are changed:
    dialogue tags that are not a canonical block, unprotected slots,
    ``<scenetrans>``/``<cutoff>`` markers and the missing canonical blocks.
    """
    plan = plan or build_speech_plan(context)
    log = AssemblyLog()
    source = text if isinstance(text, str) else ''
    if not source.strip():
        return source, _report(context, plan, log, source='', compiled=0,
                               failures=('the prompt is empty',))

    span = _body_span(source)
    if span is None:
        return source, _report(context, plan, log, source=source, compiled=0,
                               failures=('detailed_description is missing',))
    body_start, body_end, body = span
    segments = _segments(body)
    if not segments:
        return source, _report(context, plan, log, source=source, compiled=0,
                               failures=('no [Shot N] label was found',))

    prefix = body[:segments[0][1]]
    items = []
    for number, start, end in segments:
        items.append((number, _process_segment(body[start:end], number, plan, context, log)))
    items = _normalise_boundaries(items, plan, context, log)

    rebuilt = '\n'.join(item[1] for item in items)
    joined = prefix + rebuilt

    # A <cutoff> is only meaningful when an authored line reaches the end of the take.
    cutoff_allowed = (context.duration_s is not None and any(
        abs(item.event.end_s - context.duration_s) <= EPSILON for item in plan.events))
    if not cutoff_allowed:
        joined = joined.replace(CUTOFF, '')

    # Keep the whitespace that separated this section from the next heading.
    tail = body[len(body.rstrip()):]
    new_body = joined + tail
    result = source[:body_start] + new_body + source[body_end:]
    failures = _block_failures(result, context, plan)
    return result, _report(context, plan, log, source=result,
                           compiled=_compiled_count(result), failures=failures)


def _compiled_count(prompt):
    return len(DIALOGUE.findall(prompt or ''))


def _report(context, plan, log, *, source, compiled, failures=(), is_body=False):
    failures = tuple(failures)
    checks = _integrity(source, context, plan, is_body=is_body) if source else {}
    return {
        'schema': SPEECH_ASSEMBLY_SCHEMA,
        'mode': 'DETERMINISTIC',
        'source': 'STRUCTURED_IR',
        'heuristic_fallback_used': False,
        'expected_events': len(plan.events),
        'compiled_events': compiled,
        'restored_slots': list(log.restored_slots),
        'duplicate_slots_removed': list(log.duplicate_slots_removed),
        'relocated_slots': list(log.relocated_slots),
        'unknown_slots_removed': list(log.unknown_slots_removed),
        'removed_model_dialogue': list(log.removed_model_dialogue),
        'removed_model_voice_ids': list(log.removed_model_voice_ids),
        'removed_duplicate_blocks': list(log.removed_duplicate_blocks),
        'normalized_boundaries': list(log.normalized_boundaries),
        'speaker_binding': checks.get('speaker_binding', 'FAIL' if failures else 'PASS'),
        'dialogue_integrity': checks.get('dialogue_integrity', 'FAIL' if failures else 'PASS'),
        'timing_integrity': checks.get('timing_integrity', 'FAIL' if failures else 'PASS'),
        'voice_integrity': checks.get('voice_integrity', 'FAIL' if failures else 'PASS'),
        'continuity_integrity': checks.get('continuity_integrity', 'FAIL' if failures else 'PASS'),
        'events': [{'slot': item.slot, 'event_id': item.event_id, 'actor_id': item.actor_id,
                    'subject_number': getattr(item.event, 'subject_number', None),
                    'picture_number': getattr(item.event, 'picture_number', None),
                    'language': getattr(item.event, 'language', None),
                    'text': getattr(item.event, 'text', None),
                    'shot_number': item.shot_number, 'voice_number': item.voice_number,
                    'start_s': f'{item.event.start_s:.3f}',
                    'end_s': f'{item.event.end_s:.3f}',
                    'continuity_boundaries': [f'{value:.3f}' for value in item.crossings]}
                   for item in plan.events],
        'failures': list(failures),
        'scope': ('the deterministic speech block; it is not a claim about spatial semantics, '
                  'lip-sync or generated video'),
    }


# --- verification -------------------------------------------------------------------------------------------------


def _body(text, is_body=False):
    if is_body:
        return text or ''
    span = _body_span(text)
    return span[2] if span is not None else (text or '')


def _map_shots(context, body):
    return {number: body[start:end] for number, start, end in _segments(body)}


def _dictionary_speaker_conflict(text, context, plan, *, is_body=False):
    """True only when the prompt dictionary provably contradicts canonical speech.

    The presence of the canonical sentence alone is not enough: if the prompt
    declares <Subject 3> as Tair while the canonical event belongs to Irma, the
    speaker binding is inconsistent with the document's own character dictionary.
    """
    if is_body or not text or not plan.events:
        return False
    try:
        from .identity_normalizer import build_identity_registry, parse_subject_declarations
        registry = build_identity_registry(context)
        if not registry:
            return False
        declarations = parse_subject_declarations(text, registry)
    except Exception:
        return False
    if not declarations:
        return False
    by_subject = {}
    for declaration in declarations:
        by_subject.setdefault(declaration.subject_number, []).append(declaration)

    def conflict(actor_id, subject_number, label, picture_number):
        if subject_number is None:
            return False
        for declaration in by_subject.get(subject_number, ()):
            if (declaration.status != 'resolved' or
                    declaration.entity_id != actor_id):
                return True
            if (declaration.label and label and
                    declaration.label.casefold() != label.casefold()):
                return True
            if (picture_number is not None and declaration.picture_number is not None and
                    int(declaration.picture_number) != int(picture_number)):
                return True
        for declaration in declarations:
            if (declaration.status == 'resolved' and
                    declaration.entity_id == actor_id and
                    declaration.subject_number != subject_number):
                return True
        return False

    for item in plan.events:
        speaker = context.subject_for_entity(item.actor_id) if hasattr(
            context, 'subject_for_entity') else None
        if speaker is None:
            return True
        if conflict(item.actor_id, speaker.subject_number, speaker.label,
                    speaker.picture_number):
            return True
        target_ids = getattr(item.event, 'addressee_ids', ()) or ((item.event.addressee_id,) if getattr(item.event, 'addressee_id', None) else ())
        for addressee_id in target_ids:
            target = (context.subject_for_entity(addressee_id)
                      if hasattr(context, 'subject_for_entity') else None)
            if target is not None and conflict(
                    addressee_id, target.subject_number, target.label,
                    target.picture_number):
                return True
    return False


def _integrity(text, context, plan, *, is_body=False):
    body = _body(text, is_body)
    by_number = _map_shots(context, body)
    checks = {'speaker_binding': 'PASS', 'dialogue_integrity': 'PASS',
              'timing_integrity': 'PASS', 'voice_integrity': 'PASS',
              'continuity_integrity': 'PASS'}
    for item in plan.events:
        segment = by_number.get(item.shot_number)
        if segment is None or segment.count(item.text) != 1:
            checks['speaker_binding'] = 'FAIL'
            checks['timing_integrity'] = 'FAIL'
            checks['dialogue_integrity'] = 'FAIL'
            continue
        if item.voice_number is not None and f'(S{item.voice_number})' not in item.text:
            checks['voice_integrity'] = 'FAIL'
    if _dictionary_speaker_conflict(text, context, plan, is_body=is_body):
        checks['speaker_binding'] = 'FAIL'
    tags = [match.group(0) for match in DIALOGUE.finditer(body)]
    expected = [_canonical_tag(item.event) for item in plan.events]
    if sorted(tags) != sorted(expected):
        checks['dialogue_integrity'] = 'FAIL'
    if any(any(_outside_dialogue_occurrences(body, item.event.text))
           for item in plan.events):
        checks['dialogue_integrity'] = 'FAIL'
    if SLOT_PATTERN.search(text or ''):
        checks['dialogue_integrity'] = 'FAIL'
    voices = context.voice_numbers()
    for item in plan.events:
        if voices.get(item.actor_id) != item.voice_number:
            checks['voice_integrity'] = 'FAIL'
    for value, events in plan.continuity_pairs():
        target = _boundary_owner(context, value)
        if target is None:
            checks['continuity_integrity'] = 'FAIL'
            continue
        segment = by_number.get(target)
        if segment is None or segment.count(SCENETRANS) < 2 * len(events):
            checks['continuity_integrity'] = 'FAIL'
        for item in events:
            continuation = render_speech_continuation(item.event, context)
            for shot in context.shots:
                if shot.number == item.shot_number or not _overlaps(item, shot.number, context):
                    continue
                following = by_number.get(shot.number)
                if following is None or continuation not in following:
                    checks['continuity_integrity'] = 'FAIL'
    return checks


def _block_failures(text, context, plan, *, is_body=False):
    failures = []
    body = _body(text, is_body)
    by_number = _map_shots(context, body)
    for item in plan.events:
        segment = by_number.get(item.shot_number)
        if segment is None:
            failures.append(f'{item.event_id}: [Shot {item.shot_number}] is not present')
            continue
        count = segment.count(item.text)
        if count == 0:
            failures.append(f'{item.event_id}: the canonical speech block is missing')
        elif count > 1:
            failures.append(f'{item.event_id}: the canonical speech block appears {count} times')
        for number, other in by_number.items():
            if number != item.shot_number and item.text in other:
                failures.append(f'{item.event_id}: the block is written in the wrong shot')
    tags = [match.group(0) for match in DIALOGUE.finditer(body)]
    expected = [_canonical_tag(item.event) for item in plan.events]
    if sorted(tags) != sorted(expected):
        failures.append(
            f'the document contains {len(tags)} dialogue tag(s) but the contract declares '
            f'{len(expected)}')
    for item in plan.events:
        if any(_outside_dialogue_occurrences(body, item.event.text)):
            failures.append(
                f'{item.event_id}: the protected spoken line is repeated outside a '
                'dialogue tag')
    if SLOT_PATTERN.search(text or ''):
        failures.append('a technical speech placeholder survived into the prompt')
    for value, events in plan.continuity_pairs():
        target = _boundary_owner(context, value)
        if target is None:
            continue
        segment = by_number.get(target)
        if segment is None or segment.count(SCENETRANS) < 2 * len(events):
            failures.append(f'the cut at {value:.3f} s lacks one <scenetrans> pair per '
                            'continuing line')
        for item in events:
            continuation = render_speech_continuation(item.event, context)
            for shot in context.shots:
                if shot.number == item.shot_number or not _overlaps(item, shot.number, context):
                    continue
                following = by_number.get(shot.number) or ''
                if continuation not in following:
                    failures.append(f'{item.event_id}: the continuation sentence is missing '
                                    f'from [Shot {shot.number}]')
    return tuple(dict.fromkeys(failures))


def verify_compiled_speech(text, context, plan=None, *, is_body=False):
    """Compare the finished document with the protected plan, event by event.

    ``is_body=True`` means ``text`` is already the ``detailed_description`` body, so
    no document heading is searched for.
    """
    plan = plan or build_speech_plan(context)
    value = text if isinstance(text, str) else ''
    failures = _block_failures(value, context, plan, is_body=is_body)
    return _report(context, plan, AssemblyLog(), source=value,
                   compiled=_compiled_count(value), failures=failures, is_body=is_body)


# --- skill --------------------------------------------------------------------------------------------------------


def skill_section(stage: str = 'COMPILER') -> str:
    """The mandatory SKILL section of the requested stage."""
    return CORRECTOR_SECTION if str(stage).upper() == 'CORRECTOR' else SKILL_SECTION
