"""Compact presentation of the Semantic Fact Contract for the language stages.

The FULL contract (``serialize_prompt_contract``) stays the only source of
obligations, identifiers and machine traceability.  This module never forms an
obligation, never re-measures and never rewrites a requirement: it groups the
same obligations and prints the values a language model must honour.  The full
fact ids, record ids, entity ids, source paths and fact queries stay in the FULL
contract and are addressed here by the unique ``obligation_id``.

Both DeepSeek stages receive this same text plus the identifier of the full
contract, so the compiler and the auditor check the same obligations.
"""
from __future__ import annotations

import re

_HEADER = (
    'SEMANTIC FACT CONTRACT — COMPACT',
)


def _payload(item) -> dict:
    return item if isinstance(item, dict) else item.payload()


def _number(value) -> str:
    if value is None:
        return ''
    return str(value)


_MEASUREMENT_WORDS = {
    'optical_axis_depth': ('optical-axis depth', 'optical axis depth', 'optical depth'),
    'camera_distance': ('camera distance',),
    'eye_distance': ('eye distance',),
    'surface_depth': ('surface depth',),
    'footprint_distance': ('footprint distance', 'surface distance', 'footprint gap'),
    'centre_distance': ('centre distance', 'centre to centre', 'centre-to-centre',
                        'centre and centre'),
    'screen_bounds': ('screen bounds', 'frame bounds', 'screen edges', 'screen region',
                      'screen', 'bounds', '%'),
    'height_above_support': ('height above', 'above the support'),
    'anchor_distance': ('anchor distance',),
    'world_position': ('world position', 'position'),
    'montage_interval': ('cut', 'shot boundary', 'montage'),
    'speech_interval': ('interval', 'dialogue', 'speech'),
    'timed_change': ('change', 'changes'),
    'screen_order': ('left of', 'right of', 'order'),
    'screen_overlap': ('overlap',),
    'visible_fraction': ('visible', 'fraction'),
    'camera_placement': ('camera',),
    'projected_axis': ('axis',),
    'footprint_contact': ('footprint', 'contact'),
    'body_direction': ('body', 'faces', 'facing', 'facing direction'),
}

_FRAME_WORDS = {
    'screen': ('screen', 'frame', '%', 'pixel'),
    'camera': ('camera', 'view'),
    'world': ('world', 'north', 'south', 'east', 'west'),
    'entity_local': ('local', 'along', 'end', 'edge'),
    'anatomical': ('anatomical', 'body', 'left', 'right'),
    'categorical': ('identity', 'kind', 'reference'),
}

_SCOPE_WORDS = {
    'whole_take': ('take', 'start of take', 'station'),
    'shot': ('shot',),
    'frame': ('frame', 'screen', 'rendered', 'sampled', 'mask', 'opening', '%'),
    'interval': ('interval', 's', 'change'),
    'instant': ('at ', 'instant'),
    'start_of_take': ('start of take', 'take'),
}


def _carried(field: str, value, requirement: str) -> bool:
    """True when the requirement already states this field without ambiguity.

    The check is deliberately literal: the field is dropped only when its exact
    wording, its conventional Subject/Picture tag or its declared synonyms are
    present in the text. A field whose meaning is not found stays in the line.
    """
    if value in (None, ''):
        return False
    text = requirement.casefold()
    if field == 'unit':
        token = str(value).casefold()
        if token in ('m', 's', 'deg'):
            return bool(re.search(r'\d\s*' + re.escape(token) + r'\b', text))
        if token == '%':
            return '%' in text
        return token in text
    if field in ('subject_number', 'picture_number'):
        label = 'subject' if field == 'subject_number' else 'picture'
        return f'<{label} {value}>'.casefold() in text or f'{label} {value}' in text
    if field == 'measurement':
        words = _MEASUREMENT_WORDS.get(str(value), (str(value).replace('_', ' '),))
        return any(word in text for word in words)
    if field == 'coordinate_frame':
        words = _FRAME_WORDS.get(str(value))
        return bool(words) and any(word in text for word in words)
    if field == 'temporal_scope':
        words = _SCOPE_WORDS.get(str(value))
        return bool(words) and any(word in text for word in words)
    return False


def _metadata(item: dict, shot_scope: str | None = None) -> str:
    requirement = str(item.get('requirement') or '')
    fields = []
    measurement = item.get('measurement')
    if measurement:
        # The measurement kind is never dropped unless the requirement already names it:
        # two distances of different kinds must not be substituted for each other.
        if not _carried('measurement', measurement, requirement):
            fields.append('measurement=' + str(measurement))
    for name in ('unit', 'coordinate_frame', 'temporal_scope'):
        value = item.get(name)
        if name == 'coordinate_frame' and str(value).lower() in ('none', 'null'):
            continue
        if name == 'temporal_scope':
            # The group header already states the plan a value belongs to.
            if str(value) == 'whole_take' and not shot_scope:
                continue
            if str(value) == 'shot' and shot_scope:
                continue
        if value and not _carried(name, value, requirement):
            fields.append(f'{name}={value}')
    if item.get('subject_number') is not None:
        value = item['subject_number']
        if not _carried('subject_number', value, requirement):
            fields.append(f'subject={value}')
    if item.get('picture_number') is not None:
        value = item['picture_number']
        if not _carried('picture_number', value, requirement):
            fields.append(f'picture={value}')
    if item.get('first_appearance') and 'first appearance' not in requirement.casefold():
        fields.append('first_appearance')
    return ';'.join(fields)


def serialize_compact_contract(obligations, *, context: dict | None = None) -> str:
    """Render the same obligations in a compact, grouped, still-complete form.

    ``context`` carries the identifiers of the full contract (``context_id``,
    ``contract_sha256``, ``registry_sha256``) so a consumer can resolve every
    obligation id back to the FULL contract.
    """
    from collections import defaultdict

    items = [_payload(item) for item in obligations]
    groups = defaultdict(list)

    for item in items:
        key = (
            item.get("shot_id") or "WORLD",
            item["category"],
            item["verification_mode"],
        )

        groups[key].append(item)

    lines = list(_HEADER)
    context = context or {}
    for key, label in (('context_id', 'CONTEXT_ID'), ('contract_sha256', 'FULL_CONTRACT_SHA256'),
                       ('registry_sha256', 'REGISTRY_SHA256')):
        if context.get(key):
            lines.append(f'{label}={context[key]}')
    modes = defaultdict(int)
    for item in items:
        modes[item['verification_mode']] += 1
    lines.append('OBLIGATIONS=' + str(len(items)) + ' | ' + ' '.join(
        f'{name}={modes[name]}' for name in ('EXACT', 'SEMANTIC', 'CONTEXT_ONLY') if modes[name]))
    requirement_chars = sum(len(str(item.get('requirement') or '')) for item in items)
    lines.append(f'REQUIREMENT_CHARACTERS={requirement_chars}')

    for key, group in sorted(groups.items()):
        shot, category, mode = key

        lines.append(
            f'[{shot} | {category} | {mode}]'
        )

        for item in sorted(
            group,
            key=lambda x: x["obligation_id"],
        ):
            metadata = _metadata(item, None if shot == 'WORLD' else shot)
            lines.append(
                f'{item["obligation_id"]} | '
                f'{metadata or "-"} | '
                f'{item["requirement"]}'
            )

    return "\n".join(lines) + '\n'


def serialize_contract_compact(contract) -> str:
    """Compact form of a :class:`PromptContract` with its full-contract identity."""
    return serialize_compact_contract(
        contract.obligations,
        context={
            'context_id': contract.context_id,
            'contract_sha256': contract.contract_sha256,
            'registry_sha256': contract.registry_sha256,
        })


def compact_contract_stats(contract, text: str | None = None,
                           full_text: str | None = None) -> dict:
    """Volume and coverage counts of the compact presentation (not a semantic score)."""
    text = serialize_contract_compact(contract) if text is None else text
    payloads = [item.payload() for item in contract.obligations]
    return {
        'compact_characters': len(text),
        'compact_words': len(text.split()),
        'full_characters': None if full_text is None else len(full_text),
        'obligations_total': len(payloads),
        'exact': sum(1 for item in payloads if item['verification_mode'] == 'EXACT'),
        'semantic': sum(1 for item in payloads if item['verification_mode'] == 'SEMANTIC'),
        'context_only': sum(1 for item in payloads if item['verification_mode'] == 'CONTEXT_ONLY'),
        'requirement_characters': sum(len(item['requirement']) for item in payloads),
    }
