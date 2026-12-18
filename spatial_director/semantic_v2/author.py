"""Authored appearance and environment parsing.

Only appearance and environment prose is read here.  Spatial semantics come from
the fact registry; this module never derives a position, orientation or camera.
"""
from __future__ import annotations

import re

from .facts import FactRegistry


class AuthorError(ValueError):
    """The author block does not provide the appearance needed by the edit."""


def _description(body):
    match = re.match(r'[^.]+\.\s*(.+)', body)
    return match.group(1).strip() if match else body.strip()


# A definition is marked by the colon after the reference. A plain mention of
# ``<Picture N>`` inside prose is not a definition and must not start a block.
_PICTURE_DEFINITION = re.compile(r'<Picture\s+(\d+)>\s*:', re.I)


def _appearance_block(source):
    """The authored appearance definitions, without generated or staging sections."""
    text = (source or '').replace('\r\n', '\n').replace('\r', '\n')
    lock = re.search(r'(?ms)^\[SCENE LOCK\]\s*$\n?(.*?)(?=^\[[A-Z][^\]]*\]\s*$|\Z)', text)
    body = lock.group(1) if lock else text
    # Only the standalone heading ends the authored block. A prose mention of
    # "WORLD SPATIAL RELATIONS" (for example the SOURCE AUTHORITY sentence) is
    # part of the appearance block, not its boundary.
    body = re.split(r'(?m)^[ \t]*WORLD SPATIAL RELATIONS[ \t]*\r?$', body, 1)[0]
    body = re.split(r'(?m)^Initial staging:', body, 1)[0]
    return body


def likeness(registry: FactRegistry) -> dict[str, dict]:
    """Every Picture definition, keyed by its canonical entity, not by line."""
    by_picture = {}
    for entity in registry.characters():
        if entity.picture is not None:
            by_picture.setdefault(int(entity.picture), []).append(entity)
    body = _appearance_block(registry.author_text)
    headers = list(_PICTURE_DEFINITION.finditer(body))
    result = {}
    for index, header in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(body)
        content = re.sub(r'\s+', ' ', body[header.end():end]).strip()
        if not content:
            continue
        entities = by_picture.get(int(header.group(1))) or []
        if len(entities) != 1:
            continue
        entity = entities[0]
        entry = {'description': _description(content),
                 'source_quote': body[header.start():end].strip()}
        if entity.source_id in result:
            # Keep the first definition and expose the conflict instead of
            # silently letting the later block replace the earlier one.
            result[entity.source_id].setdefault('conflicting_definitions', []).append(
                entry['source_quote'])
            continue
        result[entity.source_id] = entry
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
            if stripped.startswith('SOURCE AUTHORITY:'):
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
