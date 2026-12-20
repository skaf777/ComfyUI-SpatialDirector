"""Canonical entity identity shared by every SpatialDirector report.

``EntityRegistry`` is built once from the complete source scene. Every text report, structured
report and occlusion record refers to an entity by its original immutable ID internally and
resolves the readable name through this one registry at serialization time. The registry never
depends on visibility filtering, shot boundaries or peripheral angles, so the same entity keeps
one name in every section and every shot.

``entries`` carries the scene facts an ASCII Spatial Map needs later (kind, position, size and
orientation), but the map itself is not implemented here.
"""

import re

FALLBACK_NAMES = {'wall': 'Wall', 'object': 'Object', 'opening': 'Opening',
                  'placeholder': 'Landmark', 'character': 'Character'}

_TRAILING_INDEX = re.compile(r'^(?P<base>.+?)\s*\((?P<number>\d+)\)$')


def _items(value):
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def entity_id(kind, raw):
    """The immutable source identifier of one scene record, or ``None``."""
    key = (raw.get('char_id') or raw.get('object_id')) if kind == 'character' else raw.get('id')
    return str(key) if key else None


def scene_records(scene):
    """``(kind, raw)`` for every registered scene entry, in one canonical order.

    Walls, openings, placeholders and objects come from ``geometry``; characters come from the
    top-level character list. This is the single iteration order used by the registry, the
    projected entities and the structured scene reports.
    """
    if not isinstance(scene, dict):
        return
    geometry = scene.get('geometry') if isinstance(scene.get('geometry'), dict) else {}
    subject_object_ids = {item.get('object_id') for item in _items(scene.get('characters'))
                          if item.get('subject_type') == 'OBJECT' and item.get('object_id')}
    for kind, field in (('wall', 'walls'), ('opening', 'openings'),
                        ('placeholder', 'placeholders'), ('object', 'objects')):
        for item in _items(geometry.get(field)):
            if kind == 'object' and scene.get('scene_type') in ('SPACE', 'SURFACE') and item.get('id') in subject_object_ids:
                continue
            yield kind, item
    for item in _items(scene.get('characters')):
        yield 'character', item


def _text(value):
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def _picture(value):
    text = _text(value)
    if text is None:
        return None
    text = text.strip('<>').strip()
    return text or None


def _base_name(kind, raw, index):
    """Readable base name: the authored name, else a natural kind name with an ordinal."""
    name = raw.get('name')
    if isinstance(name, str):
        text = name.strip()
        if text and '\ufffd' not in text:
            return text
    return f'{FALLBACK_NAMES.get(kind, kind.title())} {index}'


def _strip_index(label):
    match = _TRAILING_INDEX.match(label)
    if match is None:
        return None
    base = match.group('base').strip()
    return base or None


def labels_for(entries):
    """One unique label per ``(key, base)`` entry, preserving order and duplicate keys.

    Repeated base names are numbered ``(1)``, ``(2)``. Pre-numbered author names are un-numbered
    only when their bare form is also present, so the result stays unambiguous without renaming
    a lone authored ``(2)``.
    """
    entries = list(entries)
    present = {base for _, base in entries}
    normalized = []
    for key, base in entries:
        bare = _strip_index(base)
        if bare and bare != base and bare in present:
            base = bare
        normalized.append((key, base))
    counts = {}
    for _, base in normalized:
        counts[base] = counts.get(base, 0) + 1
    used = set()
    seen = {}
    labels = []
    for _, base in normalized:
        if counts[base] > 1:
            seen[base] = seen.get(base, 0) + 1
            label = f'{base} ({seen[base]})'
        else:
            label = base
        if label in used:
            # A generated suffix can still meet an authored label. Advance until unique.
            number = seen.get(base, 0)
            while True:
                number += 1
                candidate = f'{base} ({number})'
                if candidate not in used:
                    break
            seen[base] = number
            label = candidate
        used.add(label)
        labels.append(label)
    return labels


def unique_labels(entries):
    """Map entity keys to unique labels for a ``(key, base)`` iterable.

    Entries with a unique base label keep it unchanged; repeated names are suffixed ``(1)``,
    ``(2)``. Duplicate keys keep the first label for compatibility; use :func:`labels_for` when
    every occurrence must stay addressable.
    """
    entries = [(key, base) for key, base in entries if key is not None]
    labels = labels_for(entries)
    result = {}
    for (key, _), label in zip(entries, labels):
        result.setdefault(key, label)
    return result


class EntityEntry:
    """One scene entity: immutable source ID, canonical label and source facts."""

    __slots__ = ('id', 'label', 'kind', 'reference', 'picture',
                 'position', 'size', 'orientation_deg')

    def __init__(self, id, label, kind, reference=None, picture=None,
                 position=None, size=None, orientation_deg=None):
        self.id = id
        self.label = label
        self.kind = kind
        self.reference = reference
        self.picture = picture
        self.position = position
        self.size = size
        self.orientation_deg = orientation_deg

    def as_dict(self):
        return {'id': self.id, 'label': self.label, 'kind': self.kind,
                'reference': self.reference, 'picture': self.picture,
                'position': self.position, 'size': self.size,
                'orientation_deg': self.orientation_deg}

    def __repr__(self):
        return f'EntityEntry({self.id!r} -> {self.label!r}, kind={self.kind!r})'


class EntityRegistry:
    """One canonical identity for every entity of one scene.

    Build it with :meth:`from_scene` before any visibility filtering. ``label(id)`` returns the
    readable name, ``get(id)`` the entry, and ``entries`` the ordered immutable records.
    """

    def __init__(self, entries):
        self.entries = tuple(entries)
        by_id = {}
        for entry in self.entries:
            by_id.setdefault(entry.id, []).append(entry)
        self._by_id = by_id

    @classmethod
    def from_scene(cls, scene):
        records = []
        counters = {}
        for kind, raw in scene_records(scene):
            counters[kind] = counters.get(kind, 0) + 1
            key = entity_id(kind, raw)
            if key is None:
                continue
            records.append((key, kind, _base_name(kind, raw, counters[kind]), raw))
        labels = labels_for([(key, base) for key, _, base, _ in records])
        entries = []
        for (key, kind, _, raw), label in zip(records, labels):
            position = raw.get('position')
            size = raw.get('size')
            entries.append(EntityEntry(
                key, label, kind,
                reference=_text(raw.get('reference_ref_id')),
                picture=_picture(raw.get('picture')),
                position=dict(position) if isinstance(position, dict) else None,
                size=dict(size) if isinstance(size, dict) else None,
                orientation_deg=raw.get('orientation_deg')))
        return cls(entries)

    # --- lookup ---------------------------------------------------------------------------------
    def get(self, entity_id):
        """The first entry with this source ID, or ``None``."""
        if entity_id is None:
            return None
        items = self._by_id.get(str(entity_id))
        return items[0] if items else None

    def entry(self, entity_id, occurrence=0):
        """The entry for one occurrence of an ID, so duplicate IDs stay distinguishable."""
        if entity_id is None:
            return None
        items = self._by_id.get(str(entity_id))
        if not items or occurrence >= len(items):
            return None
        return items[occurrence]

    def label(self, entity_id):
        """Canonical readable label, or the source ID when the entity is unknown."""
        entry = self.get(entity_id)
        if entry is not None:
            return entry.label
        return '' if entity_id is None else str(entity_id)

    def label_for(self, entity_id, occurrence=0):
        entry = self.entry(entity_id, occurrence)
        return entry.label if entry is not None else self.label(entity_id)

    def label_map(self):
        """One canonical label per source ID. Duplicate IDs keep the first occurrence."""
        result = {}
        for entry in self.entries:
            result.setdefault(entry.id, entry.label)
        return result

    @property
    def labels(self):
        return self.label_map()

    def __contains__(self, entity_id):
        return self.get(entity_id) is not None

    def __iter__(self):
        return iter(self.entries)

    def __len__(self):
        return len(self.entries)
