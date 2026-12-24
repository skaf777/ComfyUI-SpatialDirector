"""Canonical identity normalization for MiniMax H3 prompts.

The protected Semantic Fact Contract / Director Packet is the only authority for
the tuple ``entity_id -> name -> Subject -> Picture -> proxy_color``.  A model
answer may reorder Subject numbers; this module resolves every explicit identity
construct locally against the canonical registry and applies only the proved
changes as one transaction of non-overlapping text edits.

It never:
* parses or edits the inside of a ``<d>...</d>`` dialogue tag;
* guesses the owner of an ambiguous reference;
* uses a proxy colour as the sole proof of identity;
* performs a sequential global ``str.replace`` of Subject numbers;
* re-projects, re-renders or re-decides the scene.

Only the standard library is used.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
import json
import re

IDENTITY_NORMALIZATION_SCHEMA = 'spatialdirector.identity_normalization/1'
PROXY_COLOR = re.compile(
    r"\b(?P<color>black|white|grey|gray|red|orange|yellow|green|blue|purple|pink|brown)"
    r"\s+proxy\b",
    re.I,
)
HEADINGS = (
    'subject_definitions',
    'summary',
    'retention_analysis',
    'detailed_description',
    'overall_soundscape',
    'non_diegetic_music',
)
_HEADER = re.compile(
    r'(?m)^[ \t]*(' + '|'.join(HEADINGS) + r')[ \t]*:[ \t]*\r?$'
)
_DIALOGUE = re.compile(r'<d>.*?</d>', re.S)
_SUBJECT = re.compile(r'<Subject\s+(\d+)>')
_PICTURE = re.compile(r'<Picture\s+(\d+)>')
_SHOT = re.compile(r'\[Shot\s+(\d+)\]')


class IdentityNormalizerError(ValueError):
    """The canonical identity registry is internally inconsistent."""


@dataclass(frozen=True)
class IdentityBinding:
    entity_id: str
    label: str
    subject_number: int
    picture_number: int | None = None
    proxy_color: str | None = None


@dataclass(frozen=True)
class SubjectDeclaration:
    entity_id: str | None
    label: str | None
    subject_number: int
    picture_number: int | None
    proxy_color: str | None
    start: int
    end: int
    line_start: int
    line_end: int
    line: str
    section: str
    shot: int | None
    status: str
    reason: str | None = None


@dataclass(frozen=True)
class IdentityMention:
    kind: str
    raw: str
    start: int
    end: int
    section: str
    shot: int | None
    label: str | None
    label_span: tuple[int, int] | None
    subject_number: int
    subject_span: tuple[int, int]
    picture_number: int | None
    picture_span: tuple[int, int] | None
    proxy_color: str | None
    proxy_color_span: tuple[int, int] | None
    entity_id: str | None
    status: str
    reason: str | None = None


@dataclass(frozen=True)
class IdentityFinding:
    code: str
    severity: str
    detail: str
    section: str | None = None
    shot: int | None = None
    entity_id: str | None = None

    def to_json(self) -> dict:
        return {
            'code': self.code,
            'severity': self.severity,
            'detail': self.detail,
            'section': self.section,
            'shot': self.shot,
            'entity_id': self.entity_id,
        }


# --- registry ----------------------------------------------------------------------------------------------------


def build_identity_registry(context) -> dict[str, IdentityBinding]:
    """One canonical binding per character, with proxy colour keyed by entity_id.

    The colour is attached through ``entity_id``, never through a Subject number.
    A legacy delivery contract without ``proxies`` simply has no proxy colours.
    """
    raw = getattr(context, 'delivery_spec_json', '') or ''
    proxies: dict[str, str | None] = {}
    if raw:
        try:
            spec = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            spec = {}
        if isinstance(spec, dict):
            for item in spec.get('proxies', ()) or ():
                if not isinstance(item, dict):
                    continue
                entity_id = item.get('entity_id')
                color = item.get('color')
                if not entity_id or not color:
                    continue
                entity_id = str(entity_id)
                color = str(color).strip()
                if not color:
                    continue
                previous = proxies.get(entity_id)
                if previous is not None and previous.casefold() != color.casefold():
                    # Contradictory legacy data: do not choose one colour silently.
                    proxies[entity_id] = None
                else:
                    proxies[entity_id] = color

    registry: dict[str, IdentityBinding] = {}
    seen_subjects: dict[int, str] = {}
    for subject in getattr(context, 'subjects', ()) or ():
        entity_id = getattr(subject, 'entity_id', None)
        label = getattr(subject, 'label', None)
        subject_number = getattr(subject, 'subject_number', None)
        picture_number = getattr(subject, 'picture_number', None)
        # Minimal guard-test contexts may carry only numbers. They have no
        # canonical identity registry and are left untouched.
        if entity_id is None or not str(entity_id).strip():
            continue
        if label is None or not str(label).strip() or subject_number is None:
            continue
        entity_id = str(entity_id)
        label = str(label)
        subject_number = int(subject_number)
        picture_number = None if picture_number is None else int(picture_number)
        if entity_id in registry:
            raise IdentityNormalizerError(
                f'duplicate canonical entity_id {entity_id!r} in the identity registry')
        if subject_number in seen_subjects:
            raise IdentityNormalizerError(
                f'duplicate canonical <Subject {subject_number}> for '
                f'{entity_id!r} and {seen_subjects[subject_number]!r}')
        seen_subjects[subject_number] = entity_id
        registry[entity_id] = IdentityBinding(
            entity_id=entity_id,
            label=label,
            subject_number=subject_number,
            picture_number=picture_number,
            proxy_color=proxies.get(entity_id),
        )
    return registry


# --- offsets / sections ------------------------------------------------------------------------------------------


def _dialogue_spans(text: str):
    return [(match.start(), match.end()) for match in _DIALOGUE.finditer(text)]


def _overlaps(start: int, end: int, spans) -> bool:
    return any(start < b and end > a for a, b in spans)


def _section_spans(text: str):
    matches = list(_HEADER.finditer(text))
    if not matches:
        return [('text', 0, len(text))]
    result = []
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        result.append((match.group(1), start, end))
    return result


def _section_at(position: int, sections) -> str:
    for name, start, end in sections:
        if start <= position < end or (start <= position <= end and name == sections[-1][0]):
            return name
    return 'text'


def _shot_spans(text: str):
    matches = list(_SHOT.finditer(text))
    return [
        (int(match.group(1)), match.start(),
         matches[index + 1].start() if index + 1 < len(matches) else len(text))
        for index, match in enumerate(matches)
    ]


def _shot_at(position: int, spans):
    for number, start, end in spans:
        if start <= position < end:
            return number
    return None


def _line_span(text: str, position: int):
    start = text.rfind('\n', 0, position) + 1
    end = text.find('\n', position)
    if end < 0:
        end = len(text)
    if end > start and text[end - 1] == '\r':
        end -= 1
    return start, end


# --- parsing identity constructs --------------------------------------------------------------------------------


def _name_alternation(registry: dict[str, IdentityBinding]) -> str | None:
    labels = sorted({binding.label for binding in registry.values() if binding.label},
                    key=lambda item: (-len(item), item))
    if not labels:
        return None
    return '(?:' + '|'.join(re.escape(label) for label in labels) + ')'


def _compile_patterns(registry: dict[str, IdentityBinding]):
    names = _name_alternation(registry)
    if names is None:
        return []
    return [
        # <Subject 3> is Tair from <Picture 4>: / <Subject 1> Is Niza, from <Picture 1>:
        ('definition_from', re.compile(
            rf'(?P<subject><Subject[ \t]+(?P<s>\d+)>)[ \t]+(?:is[ \t]+)?'
            rf'(?P<name>{names})[ \t]*,?[ \t]*from[ \t]+'
            rf'(?P<picture><Picture[ \t]+(?P<p>\d+)>)', re.I)),
        # <Subject 3> Tair, <Picture 4>:
        ('definition_comma', re.compile(
            rf'(?P<subject><Subject[ \t]+(?P<s>\d+)>)[ \t]+'
            rf'(?P<name>{names})[ \t]*,[ \t]*'
            rf'(?P<picture><Picture[ \t]+(?P<p>\d+)>)', re.I)),
        # <Subject 3> Irma (<Picture 3>, orange proxy in <Video 1>)
        ('subject_name_picture', re.compile(
            rf'(?P<subject><Subject[ \t]+(?P<s>\d+)>)[ \t]+'
            rf'(?P<name>{names})\s*\((?P<inner>[^)\n]*?)'
            rf'(?P<picture><Picture[ \t]+(?P<p>\d+)>)(?P<tail>[^)\n]*)\)', re.I)),
        # Real retention form:
        # <Subject 1> (Chara, appears in [Shot 5]): ... from <Picture 2>, ...
        ('retention_named', re.compile(
            rf'(?m)^[ \t]*(?P<subject><Subject[ \t]+(?P<s>\d+)>)[ \t]*'
            rf'\([ \t]*(?P<name>{names})(?![\w-])[^)\n]*\)'
            rf'[ \t]*:[^\n]*?'
            rf'(?P<picture><Picture[ \t]+(?P<p>\d+)>)',
            re.I)),
        # <Subject 4> (<Picture 4>): ...
        ('subject_picture', re.compile(
            rf'(?m)^[ \t]*(?P<subject><Subject[ \t]+(?P<s>\d+)>)[ \t]*\('
            rf'(?P<inner>[^)\n]*?)(?P<picture><Picture[ \t]+(?P<p>\d+)>)'
            rf'(?P<tail>[^)\n]*)\)', re.I)),
        # Tair (<Subject 4>, <Picture 4>, pink proxy)
        ('pair', re.compile(
            rf'(?P<name>{names})\s*\([ \t]*'
            rf'(?P<subject><Subject[ \t]+(?P<s>\d+)>)[ \t]*,[ \t]*'
            rf'(?P<picture><Picture[ \t]+(?P<p>\d+)>)(?P<tail>[^)\n]*)\)', re.I)),
        # Tair (<Subject 4>, pink proxy) without a Picture
        ('pair_subject_only', re.compile(
            rf'(?P<name>{names})\s*\([ \t]*'
            rf'(?P<subject><Subject[ \t]+(?P<s>\d+)>)(?P<tail>[^)\n]*)\)', re.I)),
        # <Subject 3> Chara / <Subject 3> (S1) Chara (no Picture)
        ('subject_name', re.compile(
            rf'(?P<subject><Subject[ \t]+(?P<s>\d+)>)[ \t]+'
            rf'(?:\([ \t]*S\d+[ \t]*\)[ \t]+)?'
            rf'(?P<name>{names})(?![\w-])', re.I)),
        # <Subject 1> is Niza (no Picture)
        ('subject_is_name', re.compile(
            rf'(?P<subject><Subject[ \t]+(?P<s>\d+)>)[ \t]+is[ \t]+'
            rf'(?P<name>{names})(?![\w-])', re.I)),
    ]


def _colour_in_group(match, group_name: str):
    try:
        start, end = match.start(group_name), match.end(group_name)
    except (IndexError, ValueError):
        return None
    if start < 0 or end < 0:
        return None
    text = match.string[start:end]
    found = list(PROXY_COLOR.finditer(text))
    if len(found) != 1:
        return None if not found else ('multiple', None, None)
    item = found[0]
    return (item.group('color'), start + item.start('color'), start + item.end('color'))


def _resolve_identity_full(label, subject, picture, registry, indexes):
    by_subject, by_label, by_picture = indexes
    if label is not None:
        name_list = by_label.get(label.casefold(), [])
        if len(name_list) > 1:
            return None, 'ambiguous', f'label {label!r} is shared by several entities'
        if not name_list:
            return None, 'non-character', f'label {label!r} is not a canonical character'
        binding = name_list[0]
        subject_ok = subject is None or subject == binding.subject_number
        if picture is None:
            if subject_ok:
                return binding, 'resolved', None
            return None, 'ambiguous', (
                f'name {label!r} conflicts with Subject {subject} and has no '
                'corroborating Picture')
        picture_ok = binding.picture_number is None or picture == binding.picture_number
        if subject_ok and picture_ok:
            return binding, 'resolved', None
        if subject_ok:
            return binding, 'resolved', None
        if picture_ok:
            return binding, 'resolved', None
        return None, 'ambiguous', (
            f'name {label!r} conflicts with Subject {subject} and Picture {picture}')

    subject_binding = by_subject.get(subject) if subject is not None else None
    picture_list = by_picture.get(picture, []) if picture is not None else []
    picture_unique = picture_list[0] if len(picture_list) == 1 else None
    if subject is not None and picture is not None:
        if subject_binding is not None:
            if (subject_binding.picture_number is None or
                    subject_binding.picture_number == picture):
                return subject_binding, 'resolved', None
            if picture_unique is not None and picture_unique.entity_id != subject_binding.entity_id:
                return None, 'ambiguous', (
                    f'Subject {subject} and Picture {picture} point to different entities')
            return None, 'ambiguous', (
                f'Subject {subject} and Picture {picture} do not corroborate one entity')
        if not picture_list:
            # Environment or another non-character label: leave untouched.
            return None, 'non-character', ''
        if picture_unique is not None:
            return picture_unique, 'resolved', None
        return None, 'ambiguous', f'Picture {picture} is shared by several entities'
    if subject is not None:
        if subject_binding is not None:
            return subject_binding, 'resolved', None
        if picture is None:
            return None, 'non-character', ''
        return None, 'non-character', ''
    if picture is not None:
        if picture_unique is not None:
            return picture_unique, 'resolved', None
        if picture_list:
            return None, 'ambiguous', f'Picture {picture} is shared by several entities'
    return None, 'non-character', ''


def _indexes(registry: dict[str, IdentityBinding]):
    by_subject = {}
    by_label = defaultdict(list)
    by_picture = defaultdict(list)
    for binding in registry.values():
        by_subject[binding.subject_number] = binding
        by_label[binding.label.casefold()].append(binding)
        if binding.picture_number is not None:
            by_picture[binding.picture_number].append(binding)
    return by_subject, by_label, by_picture


def _parse_mentions(text: str, registry: dict[str, IdentityBinding]):
    sections = _section_spans(text)
    shots = _shot_spans(text)
    dialogue = _dialogue_spans(text)
    indexes = _indexes(registry)
    raw_mentions = []
    for order, (kind, pattern) in enumerate(_compile_patterns(registry)):
        for match in pattern.finditer(text):
            if _overlaps(match.start(), match.end(), dialogue):
                continue
            if kind == 'retention_named' and \
                    _section_at(match.start(), sections) != 'retention_analysis':
                continue
            colour_items = []
            for group in ('inner', 'tail'):
                found = _colour_in_group(match, group)
                if found is None:
                    continue
                if found[0] == 'multiple':
                    colour_items.extend([('__multiple__', None, None)])
                else:
                    colour_items.append(found)
            raw_mentions.append({
                'order': order,
                'kind': kind,
                'match': match,
                'colour_items': colour_items,
            })

    # Longest/most specific match wins; overlapping candidates are dropped.
    raw_mentions.sort(key=lambda item: (item['match'].start(),
                                        -(item['match'].end() - item['match'].start()),
                                        item['order']))
    accepted = []
    last_end = -1
    for item in raw_mentions:
        match = item['match']
        if match.start() < last_end:
            continue
        accepted.append(item)
        last_end = match.end()

    mentions: list[IdentityMention] = []
    for item in sorted(accepted, key=lambda value: value['match'].start()):
        match = item['match']
        kind = item['kind']
        label = match.group('name') if 'name' in match.groupdict() else None
        subject_number = int(match.group('s'))
        if 'p' in match.groupdict() and match.group('p') is not None:
            picture_number = int(match.group('p'))
            picture_span = (match.start('p'), match.end('p'))
        else:
            picture_number = None
            picture_span = None
        colour_items = item['colour_items']
        if colour_items and colour_items[0][0] == '__multiple__':
            proxy_colour = None
            proxy_colour_span = None
            colour_conflict = True
        elif colour_items:
            proxy_colour = colour_items[0][0]
            proxy_colour_span = (colour_items[0][1], colour_items[0][2])
            colour_conflict = False
        else:
            proxy_colour = None
            proxy_colour_span = None
            colour_conflict = False
        binding, status, reason = _resolve_identity_full(
            label, subject_number, picture_number, registry, indexes)
        if colour_conflict:
            status = 'ambiguous'
            reason = 'more than one proxy colour in one identity construct'
            binding = None
        section = _section_at(match.start(), sections)
        mention = IdentityMention(
            kind=kind,
            raw=match.group(0),
            start=match.start(),
            end=match.end(),
            section=section,
            shot=_shot_at(match.start(), shots) if section == 'detailed_description' else None,
            label=label,
            label_span=((match.start('name'), match.end('name'))
                        if 'name' in match.groupdict() else None),
            subject_number=subject_number,
            subject_span=(match.start('s'), match.end('s')),
            picture_number=picture_number,
            picture_span=picture_span,
            proxy_color=proxy_colour,
            proxy_color_span=proxy_colour_span,
            entity_id=binding.entity_id if binding is not None else None,
            status=status,
            reason=reason,
        )
        mentions.append(mention)
    return mentions, sections, shots, dialogue, indexes


def collect_identity_mentions(prompt, registry) -> list[IdentityMention]:
    """Every parsed identity construct, resolved against ``registry``."""
    if registry is None:
        return []
    if not isinstance(registry, dict):
        if hasattr(registry, 'subjects'):
            registry = build_identity_registry(registry)
        else:
            return []
    text = prompt if isinstance(prompt, str) else ''
    mentions, *_ = _parse_mentions(text, registry)
    return mentions


def parse_subject_declarations(prompt, registry) -> list[SubjectDeclaration]:
    """Resolved declaration constructs inside ``subject_definitions`` (or the whole snippet)."""
    if registry is None:
        return []
    if not isinstance(registry, dict):
        if hasattr(registry, 'subjects'):
            registry = build_identity_registry(registry)
        else:
            return []
    text = prompt if isinstance(prompt, str) else ''
    mentions, sections, shots = _parse_mentions(text, registry)[:3]
    has_named_section = any(name == 'subject_definitions' for name, _, _ in sections)
    results = []
    for mention in mentions:
        if has_named_section and mention.section != 'subject_definitions':
            continue
        if mention.kind in ('pair', 'pair_subject_only', 'subject_name', 'subject_is_name',
                            'retention_named'):
            continue
        line_start, line_end = _line_span(text, mention.start)
        if not has_named_section and mention.kind in ('subject_name_picture', 'subject_picture'):
            after = text[mention.end:line_end].lstrip()
            if not after.startswith(':'):
                continue
        results.append(SubjectDeclaration(
            entity_id=mention.entity_id,
            label=mention.label,
            subject_number=mention.subject_number,
            picture_number=mention.picture_number,
            proxy_color=mention.proxy_color,
            start=mention.start,
            end=mention.end,
            line_start=line_start,
            line_end=line_end,
            line=text[line_start:line_end],
            section=mention.section,
            shot=mention.shot,
            status=mention.status,
            reason=mention.reason,
        ))
    return results


# --- proxy ownership ---------------------------------------------------------------------------------------------


def _sentence_bounds(text: str, position: int):
    start = 0
    for match in re.finditer(r'(?:[.!?](?=\s|$))|\n', text[:position]):
        start = match.end()
    end_match = re.search(r'[.!?](?=\s|$)|\n', text[position:])
    end = position + end_match.start() if end_match is not None else len(text)
    return start, end


def _paragraph_end(text: str, start: int, limit: int) -> int:
    match = re.search(r'\r?\n[ \t]*\r?\n', text[start:limit])
    return start + match.start() if match is not None else limit


def _declaration_blocks(text, mentions, section_start, section_end: int, section_name: str):
    declarations = [
        mention for mention in mentions
        if mention.section == section_name and
        mention.kind in ('definition_from', 'definition_comma', 'subject_name_picture',
                         'subject_picture') and
        mention.status in ('resolved', 'ambiguous')
    ]
    declarations.sort(key=lambda item: item.start)
    blocks = []
    for index, mention in enumerate(declarations):
        limit = declarations[index + 1].start if index + 1 < len(declarations) else section_end
        end = _paragraph_end(text, mention.end, limit)
        if end <= mention.start:
            end = limit
        blocks.append((mention.start, end, mention))
    return blocks


def _block_owner(text, mentions, sections, position: int):
    for name, start, end in sections:
        if start <= position < end or (position == end and name == sections[-1][0]):
            blocks = _declaration_blocks(text, mentions, start, end, name)
            owner = None
            for block_start, block_end, mention in blocks:
                if block_start <= position < block_end:
                    owner = mention
                elif block_start <= position:
                    owner = mention
                else:
                    break
            if owner is not None and owner.status == 'resolved':
                return owner.entity_id
            return None
    return None


def _proxy_owner(text, match, mentions, sections, indexes, registry, name_pattern):
    by_subject, by_label, by_picture = indexes
    start, end = _sentence_bounds(text, match.start())
    sentence = text[start:end]
    candidate_ids = set()
    unresolved_identity = False
    for mention in mentions:
        if mention.end <= start or mention.start >= end:
            continue
        if mention.status == 'resolved' and mention.entity_id:
            candidate_ids.add(mention.entity_id)
        elif mention.status == 'ambiguous':
            unresolved_identity = True
    if name_pattern is not None:
        for found in name_pattern.finditer(sentence):
            options = by_label.get(found.group(0).casefold(), [])
            if len(options) == 1:
                candidate_ids.add(options[0].entity_id)
            elif len(options) > 1:
                unresolved_identity = True
    for found in _PICTURE.finditer(sentence):
        number = int(found.group(1))
        options = by_picture.get(number, [])
        if len(options) == 1:
            candidate_ids.add(options[0].entity_id)
        elif len(options) > 1:
            unresolved_identity = True
    if len(candidate_ids) == 1 and not unresolved_identity:
        return registry[next(iter(candidate_ids))]
    if len(candidate_ids) > 1 or unresolved_identity:
        return None
    # Inside a subject declaration block a pronoun sentence ("He is the pink
    # proxy") inherits the owner of its own declaration header only.
    section_start = None
    section_end = None
    section_name = None
    for name, begin, finish in sections:
        if begin <= match.start() < finish or (match.start() == finish and name == sections[-1][0]):
            section_name, section_start, section_end = name, begin, finish
            break
    sentence_text = text[start:end]
    pronoun_lead = re.match(
        r'\s*(?:he|she|they|it)\b', sentence_text, re.I) or \
        re.search(r'\bthis (?:subject|character)\b', sentence_text, re.I)
    if pronoun_lead:
        owner_id = _block_owner(text, mentions, sections, match.start())
        if owner_id is not None:
            return registry.get(owner_id)
    return None


# --- planning ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Edit:
    start: int
    end: int
    replacement: str
    entity_id: str
    label: str
    field: str
    old: object
    new: object
    section: str
    shot: int | None


def _repair_record(edit: _Edit) -> dict:
    return {
        'entity_id': edit.entity_id,
        'label': edit.label,
        'field': edit.field,
        'old': edit.old,
        'new': edit.new,
        'section': edit.section,
        'shot': edit.shot,
        'source': 'canonical identity registry',
        'stage': 'NORMALIZE IDENTITIES',
    }


def _plan(text: str, registry: dict[str, IdentityBinding]):
    mentions, sections, shots, dialogue, indexes = _parse_mentions(text, registry)
    by_subject, by_label, by_picture = indexes
    name_pattern = None
    names = _name_alternation(registry)
    if names is not None:
        name_pattern = re.compile(rf'(?<![\w-])(?:{names})(?![\w-])', re.I)

    edits: list[_Edit] = []
    unresolved: list[dict] = []
    mismatches: list[dict] = []
    touched_numbers: set[int] = set()
    mismatch_details: list[dict] = []

    def add_unresolved(detail, section=None, shot=None, entity_id=None, kind=None):
        entry = {
            'code': 'IDENTITY_AMBIGUOUS_BINDING',
            'detail': detail,
            'section': section,
            'shot': shot,
            'source': 'canonical identity registry',
            'stage': 'NORMALIZE IDENTITIES',
        }
        if entity_id is not None:
            entry['entity_id'] = entity_id
        if kind is not None:
            entry['reference_kind'] = kind
        if entry not in unresolved:
            unresolved.append(entry)

    for mention in mentions:
        if mention.status != 'resolved':
            if mention.status == 'ambiguous':
                add_unresolved(
                    f'{mention.raw[:160]!r}: {mention.reason or "ambiguous identity"}',
                    mention.section, mention.shot)
                if mention.subject_number in by_subject:
                    touched_numbers.add(mention.subject_number)
            continue
        binding = registry[mention.entity_id]
        if mention.subject_number != binding.subject_number:
            edits.append(_Edit(
                mention.subject_span[0], mention.subject_span[1],
                str(binding.subject_number), binding.entity_id, binding.label,
                'subject_number', mention.subject_number, binding.subject_number,
                mention.section, mention.shot))
            touched_numbers.add(mention.subject_number)
            touched_numbers.add(binding.subject_number)
            mismatch_details.append({
                'code': 'IDENTITY_SUBJECT_MISMATCH',
                'detail': (
                    f'{mention.raw[:160]!r}: <Subject {mention.subject_number}> is bound to '
                    f'{binding.label!r} (<Subject {binding.subject_number}>)'),
                'section': mention.section,
                'shot': mention.shot,
                'entity_id': binding.entity_id,
            })
        if (binding.picture_number is not None and
                mention.picture_number is not None and
                mention.picture_number != binding.picture_number):
            edits.append(_Edit(
                mention.picture_span[0], mention.picture_span[1],
                str(binding.picture_number), binding.entity_id, binding.label,
                'picture_number', mention.picture_number, binding.picture_number,
                mention.section, mention.shot))
            mismatch_details.append({
                'code': 'IDENTITY_PICTURE_MISMATCH',
                'detail': (
                    f'{mention.raw[:160]!r}: <Picture {mention.picture_number}> belongs to '
                    f'{binding.label!r} (<Subject {binding.subject_number}>, '
                    f'<Picture {binding.picture_number}>), not to '
                    f'{binding.label!r}'),
                'section': mention.section,
                'shot': mention.shot,
                'entity_id': binding.entity_id,
            })
        if (mention.proxy_color is not None and binding.proxy_color is not None and
                mention.proxy_color.casefold() != binding.proxy_color.casefold()):
            span = mention.proxy_color_span
            edits.append(_Edit(
                span[0], span[1], binding.proxy_color, binding.entity_id, binding.label,
                'proxy_color', mention.proxy_color, binding.proxy_color,
                mention.section, mention.shot))
            mismatch_details.append({
                'code': 'IDENTITY_PROXY_MISMATCH',
                'detail': (
                    f'{binding.label!r} (<Subject {binding.subject_number}>) has proxy colour '
                    f'{mention.proxy_color!r}; canonical proxy is {binding.proxy_color!r}'),
                'section': mention.section,
                'shot': mention.shot,
                'entity_id': binding.entity_id,
            })

    # A bare <Subject N> is not guessed once number N changed meaning somewhere in
    # the same document. On a correct or fully canonical document it is unchanged.
    mention_spans = [(mention.start, mention.end) for mention in mentions]
    for found in _SUBJECT.finditer(text):
        if _overlaps(found.start(), found.end(), dialogue):
            continue
        if any(begin <= found.start() and found.end() <= end for begin, end in mention_spans):
            continue
        number = int(found.group(1))
        if number not in by_subject:
            continue
        if number in touched_numbers:
            section = _section_at(found.start(), sections)
            shot = _shot_at(found.start(), shots) if section == 'detailed_description' else None
            add_unresolved(
                f'bare <Subject {number}> cannot be resolved after a numbering change',
                section, shot, kind='bare_subject')

    # Standalone proxy colour phrases (outside an already parsed identity construct).
    for found in PROXY_COLOR.finditer(text):
        if _overlaps(found.start(), found.end(), dialogue):
            continue
        if any(begin <= found.start() and found.end() <= end for begin, end in mention_spans):
            continue
        owner = _proxy_owner(text, found, mentions, sections, indexes, registry, name_pattern)
        if owner is None or owner.proxy_color is None:
            continue
        old = found.group('color')
        if old.casefold() == owner.proxy_color.casefold():
            continue
        section = _section_at(found.start(), sections)
        shot = _shot_at(found.start(), shots) if section == 'detailed_description' else None
        span = (found.start('color'), found.end('color'))
        edits.append(_Edit(
            span[0], span[1], owner.proxy_color, owner.entity_id, owner.label,
            'proxy_color', old, owner.proxy_color, section, shot))
        mismatch_details.append({
            'code': 'IDENTITY_PROXY_MISMATCH',
            'detail': (
                f'{owner.label!r} (<Subject {owner.subject_number}>) has proxy colour '
                f'{old!r}; canonical proxy is {owner.proxy_color!r}'),
            'section': section,
            'shot': shot,
            'entity_id': owner.entity_id,
        })

    # Deduplicate identical edits, then prove the plan is non-overlapping.
    unique_edits = []
    seen = set()
    for edit in sorted(edits, key=lambda item: (item.start, item.end, item.field)):
        key = (edit.start, edit.end, edit.replacement, edit.field)
        if key in seen:
            continue
        seen.add(key)
        unique_edits.append(edit)
    for previous, current in zip(unique_edits, unique_edits[1:]):
        if current.start < previous.end:
            add_unresolved(
                f'overlapping identity edits at {previous.start} and {current.start}; '
                'the transaction is withheld',
                current.section, current.shot)
            return mentions, [], unresolved, mismatch_details, sections, shots
    # Colour repairs are not identity-proofs; keep them in the mismatch list only
    # when a resolved owner exists (already filtered above).
    mismatches = mismatch_details
    return mentions, unique_edits, unresolved, mismatches, sections, shots


def normalize_identities(prompt, context):
    """Normalize identity constructs atomically; return ``(prompt, report)``.

    The operation is deterministic and idempotent.  ``<d>...</d>`` content is
    never touched.  Ambiguous references stay unchanged and are reported.
    """
    text = prompt if isinstance(prompt, str) else ''
    registry = build_identity_registry(context)
    report = {
        'schema': IDENTITY_NORMALIZATION_SCHEMA,
        'status': 'PASS',
        'repairs': [],
        'unresolved': [],
        'canonical_bindings': [
            {
                'entity_id': binding.entity_id,
                'label': binding.label,
                'subject_number': binding.subject_number,
                'picture_number': binding.picture_number,
                'proxy_color': binding.proxy_color,
            }
            for binding in sorted(registry.values(), key=lambda item: item.subject_number)
        ],
    }
    if not registry or not text.strip():
        return text, report
    _, edits, unresolved, _mismatches, _sections, _shots = _plan(text, registry)
    if any(item.get('reference_kind') == 'bare_subject' for item in unresolved):
        # A bare <Subject N> whose meaning changed must not be guessed. Withhold
        # every Subject reassignment so the original mismatch evidence survives
        # the next pass; non-Subject proved edits (for example a Picture or
        # proxy colour) remain local and do not erase that evidence.
        edits = [edit for edit in edits if edit.field != 'subject_number']
    if edits:
        for edit in sorted(edits, key=lambda item: item.start, reverse=True):
            text = text[:edit.start] + edit.replacement + text[edit.end:]
        # Apply in reverse start order; report in document order for stable diagnostics.
        for edit in sorted(edits, key=lambda item: (item.start, item.end, item.field)):
            report['repairs'].append(_repair_record(edit))
    report['unresolved'] = list(unresolved)
    if report['repairs'] and unresolved:
        report['status'] = 'PARTIALLY_REPAIRED'
    elif report['repairs']:
        report['status'] = 'REPAIRED'
    elif unresolved:
        report['status'] = 'UNRESOLVED'
    return text, report


# --- validation --------------------------------------------------------------------------------------------------


def _speech_dictionary_findings(prompt, context, declarations):
    """Canonical speakers/addressees must agree with the prompt's own dictionary."""
    findings: list[IdentityFinding] = []
    if not declarations:
        return findings
    by_subject = defaultdict(list)
    by_entity = defaultdict(list)
    for declaration in declarations:
        by_subject[declaration.subject_number].append(declaration)
        if declaration.entity_id is not None:
            by_entity[declaration.entity_id].append(declaration)

    def check(actor_id, subject_number, label, picture, code, role):
        if subject_number is None:
            return
        candidates = by_subject.get(subject_number, [])
        for declaration in candidates:
            if declaration.status != 'resolved':
                findings.append(IdentityFinding(
                    code, 'critical',
                    f'{role} <Subject {subject_number}> declaration is ambiguous: '
                    f'{declaration.reason or declaration.line!r}',
                    'subject_definitions', None, actor_id))
                break
            if declaration.entity_id != actor_id:
                findings.append(IdentityFinding(
                    code, 'critical',
                    f'{role} {label!r} is <Subject {subject_number}> in speech but the prompt '
                    f'dictionary binds <Subject {subject_number}> to '
                    f'{declaration.label!r} ({declaration.entity_id})',
                    'subject_definitions', None, actor_id))
                continue
            if declaration.label is not None and label and \
                    declaration.label.casefold() != label.casefold():
                findings.append(IdentityFinding(
                    code, 'critical',
                    f'{role} {label!r} disagrees with the prompt dictionary name '
                    f'{declaration.label!r} for <Subject {subject_number}>',
                    'subject_definitions', None, actor_id))
            if (picture is not None and declaration.picture_number is not None and
                    int(picture) != int(declaration.picture_number)):
                findings.append(IdentityFinding(
                    code, 'critical',
                    f'{role} {label!r} is <Picture {picture}> but the prompt dictionary binds '
                    f'<Subject {subject_number}> to <Picture {declaration.picture_number}>',
                    'subject_definitions', None, actor_id))
        # The actor also exists under another Subject in the prompt dictionary.
        others = by_entity.get(actor_id, [])
        for declaration in others:
            if declaration.status == 'resolved' and declaration.subject_number != subject_number:
                findings.append(IdentityFinding(
                    code, 'critical',
                    f'{role} {label!r} is <Subject {subject_number}> in speech but the prompt '
                    f'dictionary binds {label!r} to <Subject {declaration.subject_number}>',
                    'subject_definitions', None, actor_id))
                break

    for event in getattr(context, 'speech', ()) or ():
        actor = context.subject_for_entity(event.actor_id) if hasattr(context, 'subject_for_entity') else None
        if actor is not None:
            check(event.actor_id, actor.subject_number, actor.label,
                  actor.picture_number, 'SPEECH_SPEAKER_BINDING', 'speaker')
        else:
            check(event.actor_id, event.subject_number, event.actor_label,
                  event.picture_number, 'SPEECH_SPEAKER_BINDING', 'speaker')
        target_ids = getattr(event, 'addressee_ids', ()) or ((event.addressee_id,) if getattr(event, 'addressee_id', None) else ())
        for target_id in target_ids:
            target = (context.subject_for_entity(target_id)
                      if hasattr(context, 'subject_for_entity') else None)
            if target is not None:
                check(target_id, target.subject_number, target.label,
                      target.picture_number, 'SPEECH_ADDRESSEE_BINDING', 'addressee')
            elif getattr(event, 'addressee_number', None) is not None:
                check(target_id, event.addressee_number,
                      getattr(event, 'addressee_label', '') or '',
                      None, 'SPEECH_ADDRESSEE_BINDING', 'addressee')
    return findings


def validate_identity_bindings(prompt, context) -> tuple[IdentityFinding, ...]:
    """Read-only consistency check of the prompt against the canonical registry."""
    text = prompt if isinstance(prompt, str) else ''
    registry = build_identity_registry(context)
    if not registry or not text.strip():
        return ()
    mentions, _edits, unresolved, mismatches, sections, shots = _plan(text, registry)
    findings: list[IdentityFinding] = []
    seen = set()

    def add(code, detail, section=None, shot=None, entity_id=None, severity='critical'):
        key = (code, detail, section, shot)
        if key in seen:
            return
        seen.add(key)
        findings.append(IdentityFinding(code, severity, detail, section, shot, entity_id))

    for item in mismatches:
        add(item['code'], item['detail'], item.get('section'), item.get('shot'),
            item.get('entity_id'))
    for item in unresolved:
        add(item['code'], item['detail'], item.get('section'), item.get('shot'),
            item.get('entity_id'))

    # Declaration owner consistency: every subject declaration must resolve to
    # the canonical owner of the name and Picture in its own header.
    declarations = parse_subject_declarations(text, registry)
    for declaration in declarations:
        if declaration.status == 'ambiguous':
            add('IDENTITY_AMBIGUOUS_BINDING',
                f'{declaration.line.strip()[:160]!r}: {declaration.reason or "ambiguous"}',
                'subject_definitions', None)
        elif declaration.entity_id is not None:
            binding = registry[declaration.entity_id]
            if declaration.subject_number != binding.subject_number:
                add('IDENTITY_SUBJECT_MISMATCH',
                    f'<Subject {declaration.subject_number}> is declared for {binding.label!r}, '
                    f'canonical <Subject {binding.subject_number}>',
                    'subject_definitions', None, binding.entity_id)
            if (binding.picture_number is not None and
                    declaration.picture_number != binding.picture_number):
                add('IDENTITY_PICTURE_MISMATCH',
                    f'{declaration.line.strip()[:120]!r}: <Picture {declaration.picture_number}> '
                    f'belongs to {binding.label!r} (<Picture {binding.picture_number}>)',
                    'subject_definitions', None, binding.entity_id)

    for item in _speech_dictionary_findings(text, context, declarations):
        add(item.code, item.detail, item.section, item.shot, item.entity_id, item.severity)
    return tuple(findings)


def find_proxy_color_mismatches(prompt, context) -> list[dict]:
    """Resolved proxy colour mismatches for the legacy delivery guard."""
    text = prompt if isinstance(prompt, str) else ''
    registry = build_identity_registry(context)
    if not registry or not text.strip():
        return []
    _mentions, _edits, _unresolved, mismatches, _sections, _shots = _plan(text, registry)
    return [item for item in mismatches if item.get('code') == 'IDENTITY_PROXY_MISMATCH']


def resolve_proxy_declaration(prompt, context, entity_id):
    """Return the one definition line of ``entity_id`` in a subject-definitions text."""
    text = prompt if isinstance(prompt, str) else ''
    registry = build_identity_registry(context)
    if not registry or entity_id not in registry:
        return None
    declarations = [
        item for item in parse_subject_declarations(text, registry)
        if item.entity_id == entity_id and item.status == 'resolved'
    ]
    if len(declarations) != 1:
        return None
    declaration = declarations[0]
    return {
        'entity_id': entity_id,
        'label': registry[entity_id].label,
        'line_start': declaration.line_start,
        'line_end': declaration.line_end,
        'line': declaration.line,
        'declaration': declaration,
    }
