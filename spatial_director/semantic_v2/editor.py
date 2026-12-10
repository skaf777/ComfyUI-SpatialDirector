"""Restricted artistic editor contract.

The editor never receives or returns the full prompt.  It returns structured
additions with a shot, an optional character, an interval and an action kind.
Anything that could establish a new spatial relation is rejected and diagnosed;
the validated spatial prompt is preserved.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re

from .facts import FactRegistry

ALLOWED_KINDS = ('emotion', 'expression', 'gesture', 'gaze', 'lighting', 'atmosphere',
                 'delivery', 'action')
SHOT_KINDS = ('lighting', 'atmosphere')
_FIELDS = {'shot_id', 'character_id', 'kind', 'start_s', 'end_s', 'text'}
_OPTIONAL = {'target_id'}
_SPATIAL = re.compile(
    r'\b(left|right|behind|front|centre|center|edge|nearer|farther|beside|along|across|'
    r'toward|towards|camera|frame|screen|background|foreground|crop|visible|occluded|'
    r'position|standing|stands|walks|moves|enters|leaves|inside|outside|above|below|'
    r'over|under|between)\b', re.IGNORECASE)
_NUMBER = re.compile(r'\d')
_TAG = re.compile(r'[<>]')


@dataclass(frozen=True)
class Addition:
    shot_id: str
    character_id: str | None
    kind: str
    start_s: Decimal
    end_s: Decimal
    text: str
    target_id: str | None = None


def _time(value):
    value = Decimal(value)
    minutes = int(value // 60)
    return f'{minutes:02d}:{value - Decimal(minutes * 60):06.3f}'


def _spatial_text(text: str, kind: str) -> bool:
    if _NUMBER.search(text) or _TAG.search(text):
        return True
    if kind == 'gaze' and 'toward' in text.lower():
        # A structured target is added by the renderer; free spatial direction is not.
        return True
    return bool(_SPATIAL.search(text))


def validate_additions(raw, registry: FactRegistry) -> tuple[tuple[Addition, ...], tuple[str, ...]]:
    if raw is None:
        return (), ()
    if not isinstance(raw, list):
        return (), ('artistic additions must be an array',)
    shots = registry.shot_map()
    characters = {entity.source_id for entity in registry.characters()}
    valid: list[Addition] = []
    diagnostics: list[str] = []
    for index, item in enumerate(raw):
        where = f'addition {index + 1}'
        if not isinstance(item, dict):
            diagnostics.append(f'{where}: not an object')
            continue
        missing = _FIELDS - item.keys()
        extra = item.keys() - _FIELDS - _OPTIONAL
        if missing or extra:
            diagnostics.append(f'{where}: missing {sorted(missing)}, unknown {sorted(extra)}')
            continue
        shot_id = item['shot_id']
        if shot_id not in shots:
            diagnostics.append(f'{where}: unknown shot {shot_id!r}')
            continue
        kind = item['kind']
        if kind not in ALLOWED_KINDS:
            diagnostics.append(f'{where}: unsupported kind {kind!r}')
            continue
        character_id = item.get('character_id')
        if kind in SHOT_KINDS:
            if character_id is not None:
                diagnostics.append(f'{where}: {kind} addition cannot target a character')
                continue
        else:
            if character_id not in characters:
                diagnostics.append(f'{where}: unknown character {character_id!r}')
                continue
        target_id = item.get('target_id')
        if target_id is not None and target_id not in characters:
            diagnostics.append(f'{where}: unknown gaze target {target_id!r}')
            continue
        try:
            start = Decimal(str(item['start_s']))
            end = Decimal(str(item['end_s']))
            if not start.is_finite() or not end.is_finite() or start >= end:
                raise InvalidOperation
        except (InvalidOperation, TypeError, ValueError):
            diagnostics.append(f'{where}: invalid interval')
            continue
        shot = shots[shot_id]
        if start < shot.start_s or end > shot.end_s:
            diagnostics.append(f'{where}: interval is outside its shot')
            continue
        text = item['text']
        if not isinstance(text, str) or not text.strip() or '\n' in text or len(text) > 200:
            diagnostics.append(f'{where}: invalid action text')
            continue
        if _spatial_text(text, kind):
            diagnostics.append(f'{where}: action text may introduce a spatial instruction; rejected')
            continue
        valid.append(Addition(shot_id, character_id, kind, start, end, text.strip(), target_id))
    valid.sort(key=lambda addition: (addition.shot_id, addition.start_s, addition.character_id or '',
                                     addition.kind, addition.text))
    return tuple(valid), tuple(diagnostics)


def _phrase(addition: Addition, label: str, target: str | None) -> str:
    text = addition.text.rstrip('.')
    if addition.kind in SHOT_KINDS:
        return text
    if addition.kind in ('emotion', 'expression'):
        return f"{label}'s expression is {text}"
    if addition.kind == 'gaze':
        return f"{label}'s gaze is {text}" + (f' toward {target}' if target else '')
    if addition.kind == 'delivery':
        return f'the delivery is {text}'
    return f'{label} {text}'


def render_additions(additions, registry: FactRegistry) -> tuple[dict[str, list[str]], tuple[str, ...]]:
    labels = {entity.source_id: entity.label for entity in registry.entities}
    shots = registry.shot_map()
    by_shot: dict[str, list[str]] = {}
    diagnostics: list[str] = []
    for addition in additions:
        shot = shots[addition.shot_id]
        label = labels.get(addition.character_id or '', '')
        target = labels.get(addition.target_id or '') if addition.target_id else None
        phrase = _phrase(addition, label, target)
        if not phrase:
            diagnostics.append(f'{addition.shot_id}: empty addition')
            continue
        if addition.start_s <= shot.start_s and addition.end_s >= shot.end_s:
            line = f'Throughout the shot, {phrase}.'
        else:
            line = f'From {_time(addition.start_s)} to {_time(addition.end_s)}, {phrase}.'
        by_shot.setdefault(addition.shot_id, []).append(line)
    for lines in by_shot.values():
        lines.sort()
    return by_shot, tuple(diagnostics)
