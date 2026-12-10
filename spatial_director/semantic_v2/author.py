"""Authored appearance and environment parsing.

Only appearance and environment prose is read here.  Spatial semantics come from
the fact registry; this module never derives a position, orientation or camera.
"""
from __future__ import annotations

import re

from .facts import FactRegistry


class AuthorError(ValueError):
    """The author block does not provide the appearance needed by the edit."""


def _lines(source):
    return [line.strip() for line in source.replace('\r\n', '\n').replace('\r', '\n').splitlines()
            if line.strip()]


def _description(body):
    match = re.match(r'[^.]+\.\s*(.+)', body)
    return match.group(1).strip() if match else body.strip()


def likeness(registry: FactRegistry) -> dict[str, dict]:
    by_picture = {entity.picture: entity for entity in registry.characters()
                  if entity.picture is not None}
    result = {}
    for line in _lines(registry.author_text):
        match = re.fullmatch(r'<Picture (\d+)>:\s*(.+)', line)
        if not match:
            continue
        entity = by_picture.get(int(match.group(1)))
        if entity is None:
            continue
        result[entity.source_id] = {'description': _description(match.group(2)),
                                    'source_quote': line}
    return result


def environment(registry: FactRegistry) -> dict | None:
    lines = registry.author_text.replace('\r\n', '\n').replace('\r', '\n').splitlines()
    for index, line in enumerate(lines):
        if line.strip() != '[SCENE LOCK]':
            continue
        paragraph = []
        for following in lines[index + 1:]:
            stripped = following.strip()
            if (not stripped or stripped.startswith('[') or stripped.startswith('<Picture ')
                    or stripped.startswith('Initial staging:')):
                if paragraph:
                    break
                continue
            paragraph.append(stripped)
        if paragraph:
            return {'description': ' '.join(paragraph), 'source_quote': paragraph[0]}
    return None


def require_likeness(registry: FactRegistry, visible: tuple[str, ...]) -> dict[str, dict]:
    found = likeness(registry)
    missing = [entity.label for entity in registry.characters()
               if entity.source_id in visible and entity.source_id not in found]
    if missing:
        raise AuthorError('appearance is missing for visible character(s): ' +
                          ', '.join(missing) +
                          '; provide PERFORMANCE_JSON with an appearance entry')
    return found


_SHOT_LINE = re.compile(r'^Shot\s+(\d+)\s*\|\s*([^|]+?)\s*\|\s*([^|]*?)\s*\|\s*(.*)$')
_SIDE = re.compile(r'\bfacing\s+(north|south|east|west)\b', re.IGNORECASE)


def take_directions(registry: FactRegistry) -> dict:
    """Read the authored shot directions from the existing [TAKE PROMPT] block.

    The block is authored performance data, not measured geometry.  It is used
    only when no structured performance event supplies the same direction.
    """
    lines = registry.author_text.replace('\r\n', '\n').replace('\r', '\n').splitlines()
    start = next((index for index, line in enumerate(lines)
                  if line.strip() == '[TAKE PROMPT]'), None)
    if start is None:
        return {'summary': '', 'shots': []}
    summary, shots = [], []
    summary_done = False
    for line in lines[start + 1:]:
        stripped = line.strip()
        if not stripped:
            if summary:
                summary_done = True
            continue
        if stripped.startswith('[') or stripped.startswith('CAMERA STABILITY'):
            break
        shot = _SHOT_LINE.match(stripped)
        if shot:
            shots.append({'number': int(shot.group(1)), 'range': shot.group(2).strip(),
                          'camera': shot.group(3).strip(), 'direction': shot.group(4).strip()})
        elif not shots and not summary_done:
            summary.append(stripped)
    return {'summary': ' '.join(summary), 'shots': shots}


def staging_conflicts(registry: FactRegistry) -> tuple[str, ...]:
    """Report authored body directions that the resolved take state contradicts."""
    lines = registry.author_text.replace('\r\n', '\n').replace('\r', '\n').splitlines()
    text = ' '.join(line.strip() for line in lines if line.strip().startswith('Initial staging:'))
    if not text:
        return ()
    by_picture = {entity.picture: entity for entity in registry.characters()
                  if entity.picture is not None}
    resolved = {fact.subject_id: fact.typed_value().body_direction
                for fact in registry.facts if fact.predicate.value == 'body_orientation'}
    found = []
    for chunk in re.split(r'(?=<Picture \d+>)', text):
        picture = re.match(r'<Picture (\d+)>', chunk)
        if not picture:
            continue
        entity = by_picture.get(int(picture.group(1)))
        if entity is None:
            continue
        authored = _SIDE.search(chunk)
        actual = resolved.get(entity.source_id)
        if authored and actual and authored.group(1).lower() != actual.lower():
            found.append(f'{entity.label}: authored initial staging says facing '
                         f'{authored.group(1).lower()}, resolved take state says {actual}')
    return tuple(found)
