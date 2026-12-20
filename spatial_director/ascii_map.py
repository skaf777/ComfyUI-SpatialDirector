"""Symbolic Spatial Map (SSM 1.0) for the prompt compiler.

This module is a formatter, not a spatial engine. It reads the already resolved scene,
camera and visibility analysis and the structured facts of ``unified_spatial_facts`` and
writes four compact symbolic components:

``ENTITY REGISTRY``
    canonical identity, resolved geometry and the deterministic symbol codes.
``WORLD MAP``
    the physical XZ layout at the start of the take on a quantized metric grid.
``RELATION GRAPH``
    the existing wall, parent, equipment-order and body-direction facts, one relation
    per line.
``SCREEN MAP``
    the initial rendered frame of one shot, placed from the existing screen bounds.

Nothing here re-projects the scene, re-renders a frame, re-decides visibility, moves an
entity or replaces the readable spatial description. A grid cell is a quantized cell in
the XZ plane: a shared cell records co-presence in that discretization only, never a
physical collision, contact or occlusion.
"""

import math

from .display_names import EntityRegistry, entity_id, scene_records
from .peripheral_context import _cardinal
from .spatial_relationships import footprint_axes, rectangle_corners_xz, unit_xz
from .text_numbers import number as _num
from .unified_spatial_facts import (anatomical_offset, architecture_relations,
                                    opening_wall_candidates, wall_descriptors)

CATEGORY_ORDER = {'W': 0, 'D': 1, 'A': 2, 'V': 3, 'O': 4, 'L': 5, 'P': 6, 'C': 7}

PREFERRED_CELL_M = 0.5
MAX_GRID_CELLS = 64
MIN_GRID_CELLS = 6
MIN_CELL_M = 0.02
SCREEN_COLUMNS = 32
SCREEN_BASE_ROWS = 18

EMPTY_CELL = '.'
SHARED_CELL = '+'

PREAMBLE = (
    'WORLD MAP represents physical XZ layout.',
    'SCREEN MAP represents a specific rendered frame.',
    'Grid cells are quantized representations.',
    'Exact spatial facts override grid approximations.',
    'Shared cells do not establish physical contact or occlusion.',
    'Entity identity is defined by the canonical registry.',
)

_BASE36 = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
_COMPASS = {'N': 'NORTH', 'NE': 'NORTH_EAST', 'E': 'EAST', 'SE': 'SOUTH_EAST',
            'S': 'SOUTH', 'SW': 'SOUTH_WEST', 'W': 'WEST', 'NW': 'NORTH_WEST'}
_EPSILON = 1e-7


# --- deterministic symbol codes --------------------------------------------------------------------------------------

def base36(value):
    """Deterministic 1-based base36 text: 1..9, A..Z, 10..; the width grows as needed."""
    value = max(1, int(value))
    digits = ''
    while value:
        value, remainder = divmod(value, 36)
        digits = _BASE36[remainder] + digits
    return digits


def _source_type(raw):
    """Explicit source type only; an arbitrary object name is never classified heuristically."""
    value = raw.get('type') if isinstance(raw, dict) else None
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    return text or None


def _category(kind, raw):
    if kind == 'wall':
        return 'W'
    if kind == 'opening':
        return 'A'
    if kind == 'placeholder':
        return 'L'
    if kind == 'character':
        return 'O' if raw.get('subject_type', 'HUMAN') == 'OBJECT' else 'P'
    explicit = _source_type(raw)
    if explicit == 'door':
        return 'D'
    if explicit == 'window':
        return 'V'
    return 'O'


class SymbolEntry:
    """One registered entity: immutable source ID, one code and the resolved geometry."""

    __slots__ = ('code', 'id', 'index', 'category', 'kind', 'label', 'source_type',
                 'entity', 'picture')

    def __init__(self, code, id, index, category, kind, label, source_type=None,
                 entity=None, picture=None):
        self.code = code
        self.id = id
        self.index = index
        self.category = category
        self.kind = kind
        self.label = label
        self.source_type = source_type
        self.entity = entity
        self.picture = picture

    def __repr__(self):
        return f'SymbolEntry({self.code!r}, id={self.id!r}, kind={self.kind!r})'


class CameraSymbol:
    """One shot camera at its first evaluated frame; cameras are not physical entities."""

    __slots__ = ('code', 'shot_id', 'frame_index', 'time_s', 'position', 'look_at', 'fov_y_deg')

    def __init__(self, code, shot_id, frame_index, time_s, position, look_at, fov_y_deg):
        self.code = code
        self.shot_id = shot_id
        self.frame_index = frame_index
        self.time_s = time_s
        self.position = position
        self.look_at = look_at
        self.fov_y_deg = fov_y_deg


class SymbolRegistry:
    """Codes assigned once from the complete ``EntityRegistry``.

    Codes depend only on the canonical scene order, never on the current shot, the
    resolved visibility or a movement state, so one entity keeps one code for the whole
    take. Duplicate source IDs get separate codes and an explicit warning instead of a
    false unique identity.
    """

    __slots__ = ('entries', 'cameras', 'warnings', '_by_id')

    def __init__(self, entries, cameras, warnings=()):
        self.entries = tuple(entries)
        self.cameras = tuple(cameras)
        self.warnings = tuple(warnings)
        by_id = {}
        for entry in self.entries:
            by_id.setdefault(entry.id, []).append(entry)
        self._by_id = by_id

    def entry(self, key, occurrence=0):
        items = self._by_id.get(str(key))
        if not items or occurrence >= len(items):
            return None
        return items[occurrence]

    def code(self, key, occurrence=0):
        entry = self.entry(key, occurrence)
        if entry is not None:
            return entry.code
        return None if key is None else str(key)

    def label(self, key, occurrence=0):
        entry = self.entry(key, occurrence)
        if entry is not None:
            return entry.label
        return '' if key is None else str(key)

    def camera(self, shot_id):
        for camera in self.cameras:
            if camera.shot_id == shot_id:
                return camera
        return None

    def for_ids(self, ids):
        return [entry for entry in self.entries if entry.id in ids]

    def __len__(self):
        return len(self.entries)


def _entities_by_key(analysis):
    result = {}
    for entity in analysis.get('entities') or []:
        result.setdefault(entity.key, entity)
    return result


def _scene_rows(scene):
    """``(kind, raw, key, occurrence)`` in canonical scene order."""
    counts = {}
    for kind, raw in scene_records(scene if isinstance(scene, dict) else {}):
        key = entity_id(kind, raw)
        if key is None:
            continue
        occurrence = counts.get(key, 0)
        counts[key] = occurrence + 1
        yield kind, raw, key, occurrence


def build_symbol_registry(analysis):
    """Assign deterministic codes from the complete canonical entity registry."""
    scene = analysis.get('scene') if isinstance(analysis.get('scene'), dict) else {}
    registry = analysis.get('entity_registry')
    if registry is None:
        registry = EntityRegistry.from_scene(scene)
    raws = {(key, occurrence): raw for _, raw, key, occurrence in _scene_rows(scene)}
    resolved = {}
    occurrences = {}
    for entity in analysis.get('entities') or []:
        occurrence = occurrences.get(entity.key, 0)
        occurrences[entity.key] = occurrence + 1
        resolved[(entity.key, occurrence)] = entity

    counters = {}
    seen = {}
    entries = []
    for entry in registry:
        occurrence = seen.get(entry.id, 0)
        seen[entry.id] = occurrence + 1
        raw = raws.get((entry.id, occurrence), {})
        category = _category(entry.kind, raw)
        counters[category] = counters.get(category, 0) + 1
        entries.append(SymbolEntry(
            category + base36(counters[category]),
            entry.id, counters[category], category, ('object' if category == 'O' and entry.kind == 'character' else entry.kind), entry.label,
            source_type=_source_type(raw),
            entity=resolved.get((entry.id, occurrence)) or resolved.get((entry.id, 0)),
            picture=entry.picture))

    registered = {entry.id for entry in registry}
    for (key, occurrence), entity in resolved.items():
        if key in registered:
            continue
        raw = raws.get((key, occurrence), {})
        category = _category(entity.kind, raw)
        counters[category] = counters.get(category, 0) + 1
        entries.append(SymbolEntry(
            category + base36(counters[category]),
            key, counters[category], category, ('object' if entity.is_rigid else entity.kind), entity.label or entity.name or key,
            source_type=_source_type(raw), entity=entity,
            picture=entity.picture or None))

    cameras = []
    for view in analysis.get('shots') or []:
        frames = view.get('frames') or []
        frame = next((item for item in frames if item.get('position') is not None), None)
        if frame is None:
            continue
        shot = view.get('shot')
        shot_id = getattr(shot, 'shot_id', None) or view.get('shot_id')
        index = len(cameras) + 1
        cameras.append(CameraSymbol('C' + base36(index), shot_id, frame.get('frame_index'),
                                    frame.get('time_s'), tuple(frame['position']),
                                    tuple(frame.get('target') or ()), frame.get('fov_y_deg')))

    warnings = []
    for key, items in _group_by_id(entries):
        if len(items) > 1:
            codes = ', '.join(entry.code for entry in items)
            warnings.append(f'WARNING | SOURCE_ID "{key}" occurs {len(items)} times ({codes}); '
                            'the codes stay separate but the source ID alone is ambiguous.')
    return SymbolRegistry(entries, cameras, warnings)


def _group_by_id(entries):
    grouped = {}
    for entry in entries:
        grouped.setdefault(entry.id, []).append(entry)
    return grouped.items()


# --- shared value helpers ---------------------------------------------------------------------------------------------

def _time(value):
    return f'{float(value):.3f}'


def _vector_text(values, digits=3):
    return ','.join(_num(value, digits) for value in values)


def _xz(vector):
    return float(vector[0]), float(vector[-1])


def _direction_token(vector, cardinal):
    x, z = _xz(vector)
    if math.hypot(x, z) < 1e-9:
        return 'VERTICAL'
    compass = _cardinal((x, 0.0, z), cardinal or {})
    if compass:
        return _COMPASS[compass]
    if abs(x) >= .95 and abs(z) < .1:
        return 'PLUS_X' if x > 0 else 'MINUS_X'
    if abs(z) >= .95 and abs(x) < .1:
        return 'PLUS_Z' if z > 0 else 'MINUS_Z'
    return f'X{"+" if x >= 0 else "-"}Z{"+" if z >= 0 else "-"}'


def _axis_tokens(vector, cardinal):
    """(negative end, positive end) tokens for one undirected axis."""
    x, z = _xz(vector)
    return _direction_token((-x, -z), cardinal), _direction_token((x, z), cardinal)


def _yaw_degrees(entity):
    return math.degrees(math.atan2(entity.forward[0], entity.forward[2])) % 360


def _entity_picture(entity, symbol):
    picture = entity.picture if entity is not None and entity.picture else None
    return picture or symbol.picture or '-'


def _long_axis(entity):
    axes = footprint_axes(entity)
    return axes['long_axis'] if axes is not None else None


# --- ENTITY REGISTRY --------------------------------------------------------------------------------------------------

def serialize_registry(analysis, symbols, ids=None):
    """Identity and resolved geometry, one row per registered entity, plus the cameras."""
    by_key = _entities_by_key(analysis)
    lines = ['[ENTITY REGISTRY]',
             'CODE | SOURCE_ID | NAME | KIND | CENTER_XYZ_M | BASE_XYZ_M | SIZE_XYZ_M | YAW_DEG | PICTURE']
    for symbol in symbols.entries:
        if ids is not None and symbol.id not in ids:
            continue
        entity = symbol.entity or by_key.get(symbol.id)
        kind = symbol.kind
        if symbol.source_type and symbol.source_type not in (kind,):
            kind = f'{kind} ({symbol.source_type})'
        name = symbol.label or symbol.id
        picture = _entity_picture(entity, symbol)
        if entity is None or not _has_geometry(entity):
            lines.append(f'{symbol.code} | {symbol.id} | {name} | {kind} | GEOMETRY=unresolved | - | - | - | {picture}')
            continue
        center = entity.center
        base = (center[0], center[1] - entity.half[1], center[2])
        size = (2 * entity.half[0], 2 * entity.half[1], 2 * entity.half[2])
        lines.append(f'{symbol.code} | {symbol.id} | {name} | {kind} | '
                     f'{_vector_text(center)} | {_vector_text(base)} | {_vector_text(size)} | '
                     f'{_num(_yaw_degrees(entity), 1)} | {picture}')
    unresolved = [symbol.code for symbol in symbols.entries
                  if (ids is None or symbol.id in ids) and not _has_geometry(symbol.entity or by_key.get(symbol.id))]
    if unresolved:
        lines.append(f'UNRESOLVED GEOMETRY (registered, not placed in the grid): {", ".join(unresolved)}')
    lines.append('')
    lines.append('CAMERAS (not physical scene entities; one entry per evaluated shot)')
    lines.append('CODE | SHOT_ID | FRAME_INDEX | TIME_S | POSITION_XYZ_M | LOOK_AT_XYZ_M | VERTICAL_FOV_DEG')
    for camera in symbols.cameras:
        lines.append(f'{camera.code} | {camera.shot_id} | {camera.frame_index} | {_time(camera.time_s)} | '
                     f'{_vector_text(camera.position)} | {_vector_text(camera.look_at)} | '
                     f'{_num(camera.fov_y_deg, 1)}')
    for warning in symbols.warnings:
        lines.append(warning)
    lines.append('[/ENTITY REGISTRY]')
    return lines


def _has_geometry(entity):
    if entity is None:
        return False
    return all(value is not None and math.isfinite(float(value))
               for value in (*entity.center, *entity.half))


# --- WORLD MAP grid ---------------------------------------------------------------------------------------------------

class _Grid:
    """Quantized XZ grid; square cells in world coordinates, never in screen pixels."""

    __slots__ = ('origin_x', 'origin_z', 'cell', 'cols', 'rows', 'cells')

    def __init__(self, origin_x, origin_z, cell, cols, rows):
        self.origin_x = float(origin_x)
        self.origin_z = float(origin_z)
        self.cell = float(cell)
        self.cols = int(cols)
        self.rows = int(rows)
        self.cells = {}

    def cell_of(self, x, z):
        col = int(math.floor((float(x) - self.origin_x) / self.cell))
        row = int(math.floor((float(z) - self.origin_z) / self.cell))
        return min(self.rows - 1, max(0, row)), min(self.cols - 1, max(0, col))

    def add(self, symbol, row, col):
        self.cells.setdefault((row, col), []).append(symbol)

    def add_point(self, symbol, x, z):
        self.add(symbol, *self.cell_of(x, z))

    def token(self, row, col):
        items = self.cells.get((row, col))
        if not items:
            return EMPTY_CELL
        ordered = sorted(items, key=lambda entry: (CATEGORY_ORDER.get(entry.category, 99), entry.index, entry.code))
        unique = []
        for entry in ordered:
            if entry.code not in unique:
                unique.append(entry.code)
        return SHARED_CELL.join(unique) if len(unique) > 1 else unique[0]

    def row_tokens(self, row, run_length=False):
        """One row of cell tokens; ``run_length`` folds consecutive empty cells into ``.n``."""
        tokens = []
        empty_run = 0
        for col in range(self.cols):
            token = self.token(row, col)
            if run_length and token == EMPTY_CELL:
                empty_run += 1
                continue
            if empty_run:
                tokens.append(EMPTY_CELL if empty_run == 1 else f'{EMPTY_CELL}{empty_run}')
                empty_run = 0
            tokens.append(token)
        if empty_run:
            tokens.append(EMPTY_CELL if empty_run == 1 else f'{EMPTY_CELL}{empty_run}')
        return tokens

    def lines(self, run_length=False):
        width = max(2, len(str(max(self.rows - 1, 0))))
        return [f'{row:0{width}d} ' + ' '.join(self.row_tokens(row, run_length))
                for row in range(self.rows)]


def _grid_geometry(x_min, x_max, z_min, z_max):
    width = max(float(x_max) - float(x_min), 1e-6)
    depth = max(float(z_max) - float(z_min), 1e-6)
    largest = max(width, depth)
    cell = PREFERRED_CELL_M
    if largest > cell * (MAX_GRID_CELLS - 1):
        cell = math.ceil((largest / (MAX_GRID_CELLS - 1)) * 100) / 100
    else:
        while cell > MIN_CELL_M and math.ceil(largest / cell) < MIN_GRID_CELLS:
            cell /= 2
    cols, rows = _grid_size(width, depth, cell)
    while cols > MAX_GRID_CELLS or rows > MAX_GRID_CELLS:
        cell *= 2
        cols, rows = _grid_size(width, depth, cell)
    return _Grid(float(x_min) - cell / 2, float(z_min) - cell / 2, cell, cols, rows)


def _grid_size(width, depth, cell):
    return (max(1, int(math.ceil((width + cell) / cell - 1e-9))),
            max(1, int(math.ceil((depth + cell) / cell - 1e-9))))


def _cell_intersects(cell_x, cell_z, half, entity, right, forward):
    entities_axes = (right, forward)
    entities_extents = (float(entity.half[0]), float(entity.half[2]))
    cell_axes = ((1.0, 0.0), (0.0, 1.0))
    cell_extents = (half, half)
    delta = (cell_x - float(entity.center[0]), cell_z - float(entity.center[2]))
    for axis in cell_axes + entities_axes:
        projection = delta[0] * axis[0] + delta[1] * axis[1]
        radius = (sum(abs(axis[0] * a[0] + axis[1] * a[1]) * extent
                      for a, extent in zip(cell_axes, cell_extents))
                  + sum(abs(axis[0] * a[0] + axis[1] * a[1]) * extent
                        for a, extent in zip(entities_axes, entities_extents)))
        if abs(projection) >= radius - _EPSILON:
            return False
    return True


def _footprint_cells(entity, grid):
    """Cells whose area overlaps the true oriented footprint, not its axis-aligned bounds."""
    corners = rectangle_corners_xz(entity)
    if corners is None:
        return [grid.cell_of(entity.center[0], entity.center[2])]
    xs = [float(corner[0]) for corner in corners]
    zs = [float(corner[1]) for corner in corners]
    right = unit_xz(entity.right)
    forward = unit_xz(entity.forward)
    if right is None or forward is None:
        return [grid.cell_of(entity.center[0], entity.center[2])]
    col_lo = max(0, int(math.floor((min(xs) - grid.origin_x) / grid.cell)))
    col_hi = min(grid.cols - 1, int(math.floor((max(xs) - grid.origin_x) / grid.cell)))
    row_lo = max(0, int(math.floor((min(zs) - grid.origin_z) / grid.cell)))
    row_hi = min(grid.rows - 1, int(math.floor((max(zs) - grid.origin_z) / grid.cell)))
    cells = []
    for row in range(row_lo, row_hi + 1):
        cell_z = grid.origin_z + (row + .5) * grid.cell
        for col in range(col_lo, col_hi + 1):
            cell_x = grid.origin_x + (col + .5) * grid.cell
            if _cell_intersects(cell_x, cell_z, grid.cell / 2, entity, right, forward):
                cells.append((row, col))
    if not cells:
        # A sub-cell object keeps a representation; it is never dropped for being small.
        cells.append(grid.cell_of(entity.center[0], entity.center[2]))
    return cells


def _cardinal_lines(cardinal):
    if not cardinal:
        return []
    lines = []
    for axis, positive, negative in (('X', (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0)),
                                     ('Z', (0.0, 0.0, 1.0), (0.0, 0.0, -1.0))):
        plus, minus = _cardinal(positive, cardinal), _cardinal(negative, cardinal)
        if plus and minus:
            lines.append(f'CARDINAL_{axis}=+{axis} {_COMPASS[plus]}, -{axis} {_COMPASS[minus]}')
    return lines


def _front_camera(analysis, symbols):
    frames = analysis.get('frames') or []
    if not frames:
        return None
    first = frames[0]
    if first.get('position') is None:
        return None
    return symbols.camera(first.get('shot_id'))


def serialize_world_map(analysis, symbols, ids, cardinal=None, compact=False):
    """Start-of-take physical XZ layout: footprints for geometry, markers for people/cameras.

    ``compact`` folds consecutive empty cells into ``.n`` and adds the legend for that
    run notation. The grid size, the cells and the codes are unchanged.
    """
    frames = analysis.get('frames') or []
    if frames:
        first = frames[0]
        scene_entities = first.get('scene_entities') or analysis.get('entities') or []
        time_s = float(first.get('time_s') or 0.0)
    else:
        scene_entities = analysis.get('entities') or []
        time_s = 0.0
    by_key = _entities_by_key(analysis)
    for entity in scene_entities:
        by_key[entity.key] = entity
    placed = [(symbol, by_key.get(symbol.id) or symbol.entity) for symbol in symbols.for_ids(ids)]
    placed = [(symbol, entity) for symbol, entity in placed if _has_geometry(entity)]
    camera = _front_camera(analysis, symbols)

    points = []
    for _, entity in placed:
        corners = rectangle_corners_xz(entity)
        if corners is None:
            points.append((float(entity.center[0]), float(entity.center[2])))
        else:
            points.extend((float(corner[0]), float(corner[1])) for corner in corners)
    if camera is not None:
        points.append((float(camera.position[0]), float(camera.position[2])))
    if points:
        x_min = min(point[0] for point in points)
        x_max = max(point[0] for point in points)
        z_min = min(point[1] for point in points)
        z_max = max(point[1] for point in points)
    else:
        x_min = x_max = z_min = z_max = 0.0
    grid = _grid_geometry(x_min, x_max, z_min, z_max)

    for symbol, entity in placed:
        if symbol.category == 'P':
            grid.add_point(symbol, entity.center[0], entity.center[2])
            continue
        for row, col in _footprint_cells(entity, grid):
            grid.add(symbol, row, col)
    if camera is not None:
        marker = SymbolEntry(camera.code, camera.shot_id, 0, 'C', 'camera', camera.code)
        grid.add_point(marker, camera.position[0], camera.position[2])

    lines = ['[WORLD MAP]', 'WORLD MAP', f'TIME={_time(time_s)}',
             f'GRID={grid.cols}x{grid.rows}', f'CELL_M={_num(grid.cell, 4)}',
             f'ORIGIN_X={_num(grid.origin_x, 3)}', f'ORIGIN_Z={_num(grid.origin_z, 3)}',
             'RIGHT=+X', 'DOWN=+Z', f'EMPTY={EMPTY_CELL}', f'SHARED_CELL={SHARED_CELL}']
    lines.extend(_cardinal_lines(cardinal))
    if compact:
        lines.append(f'DOTS=n means n consecutive {EMPTY_CELL} cells; every other token is one cell.')
    lines.extend(grid.lines(run_length=compact))
    lines.append('CELL_CODES are quantized footprint overlaps; P and C are position markers only.')
    entries = ((symbol.id, by_key.get(symbol.id) or symbol.entity) for symbol in symbols.for_ids(ids))
    if any(not _has_geometry(entity) for _, entity in entries):
        lines.append('UNRESOLVED GEOMETRY is listed in ENTITY REGISTRY and is not placed here.')
    lines.append('[/WORLD MAP]')
    return lines


# --- RELATION GRAPH ---------------------------------------------------------------------------------------------------

def _code(symbols, key):
    return symbols.code(key)


def serialize_relation_graph(relations, staging, symbols, cardinal=None, entities=None, ids=None):
    """Serialize the existing structured facts; never infer a relation the facts do not state."""
    cardinal = cardinal or {}
    entities = entities or {}
    selected = (lambda key: ids is None or key in ids)
    lines = ['[RELATION GRAPH]']
    relations = relations or {}
    walls = [wall for wall in relations.get('walls') or [] if selected(wall.key)]

    # Long axes are exactly the resolved footprint axes.
    for entity in sorted(entities.values(), key=lambda item: (_code(symbols, item.key) or item.key)):
        if not selected(entity.key) or entity.is_character or entity.kind not in ('wall', 'object', 'opening', 'placeholder'):
            continue
        long = _long_axis(entity)
        if long is None:
            continue
        long_half = max(entity.half[0], entity.half[2])
        short_half = min(entity.half[0], entity.half[2])
        if long_half < .25 or long_half <= short_half * 1.05:
            continue
        positive = _direction_token(long, cardinal)
        negative = _direction_token((-float(long[0]), -float(long[1])), cardinal)
        lines.append(f'LONG_AXIS({_code(symbols, entity.key)})={positive}_{negative}')

    if walls:
        raw_descriptors = {key: {'long': fact.value['long'], 'axis': fact.value['long_axis']}
                           for key, fact in wall_descriptors(walls).items()}
        for fact in architecture_relations(walls, raw_descriptors):
            codes = [_code(symbols, key) for key in fact.participants]
            if fact.relation == 'parallel wall axes':
                lines.append('PARALLEL(' + ','.join(codes) + ')')
            elif fact.relation == 'perpendicular wall axes':
                lines.append('PERPENDICULAR(' + ','.join(codes) + ')')
            elif fact.relation == 'nearest wall footprint gap':
                lines.append('WALL_GAP(' + ','.join(codes) + ',' + _num(fact.value, 2) + ')')
            elif fact.relation == 'short wall nearest boundaries':
                lines.append('SHORT_WALL_NEAREST(' + ','.join(codes) + ',' +
                             _num(fact.value['distance_m'], 2) + ')')

    opening_pairs = set()
    for entity in sorted(entities.values(), key=lambda item: (_code(symbols, item.key) or item.key)):
        if not selected(entity.key) or entity.kind != 'opening' or not walls:
            continue
        opening = _code(symbols, entity.key)
        for wall, distance in opening_wall_candidates(entity, walls).value:
            if selected(wall):
                opening_pairs.add((entity.key, wall))
                lines.append(f'OPENING_WALL({opening},{_code(symbols, wall)},{_num(distance, 2)})')

    for key, wall in sorted((relations.get('wall_of') or {}).items()):
        if selected(key) and selected(wall) and (key, wall) not in opening_pairs:
            distance = (relations.get('wall_gap') or {}).get(key)
            suffix = '' if distance is None else ',' + _num(distance, 2)
            lines.append(f'NEAR_WALL({_code(symbols, key)},{_code(symbols, wall)}{suffix})')

    for key, pairs in sorted((relations.get('above') or {}).items()):
        if not selected(key):
            continue
        inside_parents = {parent.key for parent, _ in (relations.get('inside') or {}).get(key, [])}
        for parent, value in pairs:
            if selected(parent.key) and parent.key not in inside_parents:
                lines.append(f'ABOVE_BOUNDS({_code(symbols, key)},{_code(symbols, parent.key)})')
    for key, pairs in sorted((relations.get('inside') or {}).items()):
        if not selected(key):
            continue
        for parent, value in pairs:
            if selected(parent.key):
                lines.append(f'INSIDE_BOUNDS({_code(symbols, key)},{_code(symbols, parent.key)})')
    for key, parent in sorted((relations.get('authored_parent') or {}).items()):
        if selected(key) and selected(parent):
            lines.append(f'AUTHORED_PARENT({_code(symbols, key)},{_code(symbols, parent)})')
    for key, (kind, candidates) in sorted((relations.get('ambiguous') or {}).items()):
        if not selected(key):
            continue
        codes = ','.join(_code(symbols, candidate) for candidate in candidates if selected(candidate))
        if codes:
            lines.append(f'AMBIGUOUS_PARENT({_code(symbols, key)},{kind.replace(" ", "_")},{codes})')

    # World equipment order along the parent long axis, from the negative end to the positive end.
    primary = relations.get('primary') or {}
    parents = sorted({parent for parent, _ in primary.values()}, key=lambda key: _code(symbols, key) or key)
    for parent_key in parents:
        parent = entities.get(parent_key)
        children = [child for child, relation in primary.items()
                    if relation[0] == parent_key and relation[1] == 'above' and selected(child)
                    and (relations.get('above') or {}).get(child)]
        if parent is None or len(children) < 2:
            continue
        ordered = sorted(children, key=lambda child: min(
            item[1]['u_from_negative_end'] for item in relations['above'][child]
            if item[0].key == parent_key))
        long = _long_axis(parent)
        if long is None:
            continue
        negative, positive = _axis_tokens(long, cardinal)
        codes = ','.join(_code(symbols, child) for child in ordered)
        lines.append(f'ORDER_{negative}_TO_{positive}({codes})')

    # Start-of-take character relations, from the same staging facts as CHARACTER STAGING.
    for key, state in sorted((staging or {}).items(), key=lambda item: _code(symbols, item[0]) or item[0]):
        if not selected(key):
            continue
        code = _code(symbols, key)
        person = state.get('person') or entities.get(key)
        orientation = state.get('orientation') or {}
        station = state.get('station')
        parent = state.get('parent')
        if person is not None and person.forward is not None:
            lines.append(f'BODY_DIRECTION({code},{_direction_token(person.forward, cardinal)})')
        if station is not None and parent is not None:
            side = _direction_token(station['side_world_vector'], cardinal)
            lines.append(f'NEAR_LONG_SIDE({code},{_code(symbols, parent.key)},{side})')
            lines.append(f'ALONG_FRACTION({code},{_code(symbols, parent.key)},'
                         f'{_num(station["u_from_negative_end"], 2)})')
        target = orientation.get('target')
        relative = orientation.get('relative')
        parent_code = _code(symbols, parent.key) if parent is not None else None
        target_code = _code(symbols, target.key) if target is not None else None
        if relative == 'worktop' and parent_code:
            lines.append(f'BODY_FACING_WORKTOP({code},{parent_code})')
        elif relative == 'away' and parent_code:
            lines.append(f'BODY_FACING_AWAY({code},{parent_code})')
        elif relative == 'along' and parent_code and target_code:
            relation = 'ACROSS' if orientation.get('separated') else 'ALONG'
            lines.append(f'BODY_FACING_{relation}({code},{target_code},{parent_code})')
        elif relative == 'along' and parent_code:
            lines.append(f'BODY_FACING_ALONG_AXIS({code},{parent_code})')
        elif relative == 'oblique' and parent_code:
            lines.append(f'BODY_OBLIQUE({code},{parent_code})')
        elif target_code:
            lines.append(f'BODY_FACING({code},{target_code})')

    # Nearest other character, measured by the existing centre-to-centre fact.
    people = [person for person in (state.get('person') for state in (staging or {}).values())
              if person is not None and selected(person.key)]
    for person in sorted(people, key=lambda item: _code(symbols, item.key)):
        others = [other for other in people if other.key != person.key]
        if not others:
            continue
        nearest = min(others, key=lambda other: (anatomical_offset(person, other, 'start of take').value['distance_m'],
                                                 other.key))
        distance = anatomical_offset(person, nearest, 'start of take').value['distance_m']
        lines.append(f'CHARACTER_NEAREST({_code(symbols, person.key)},{_code(symbols, nearest.key)},'
                     f'{_num(distance, 2)})')

    if len(lines) == 1:
        lines.append('NO CONFIRMED SPATIAL RELATION IS DECLARED IN THIS SCENE.')
    lines.append('[/RELATION GRAPH]')
    return lines


# --- SCREEN MAP -------------------------------------------------------------------------------------------------------

_VISIBILITY_TITLES = (('raster', 'VISIBLE_RASTER'), ('proxy', 'VISIBLE_PROXY'),
                      ('reference', 'REFERENCE_PLANES'), ('E', 'PERIPHERAL'),
                      ('H', 'OCCLUDED'), ('B', 'BEHIND_CAMERA'), ('O', 'OUTSIDE_VIEW'),
                      ('U', 'UNRESOLVED'), ('N', 'NOT_PRESENT'))
_KIND_TITLES = {kind: title for kind, title in _VISIBILITY_TITLES}


def _screen_kind(state):
    """Separate confirmed raster pixels, depth-tested proxies and approximate planes."""
    category = state.get('category')
    raw = state.get('raw') or {}
    if category == 'V':
        if raw.get('raster_visible') or state.get('basis') == 'raster_visible':
            return 'raster'
        if raw.get('camera_visible') or state.get('basis') == 'proxy_visible':
            return 'proxy'
        return 'U'
    if category == 'P':
        return 'reference'
    return category if category in ('E', 'H', 'B', 'O', 'U', 'N') else 'U'


def _screen_bounds(state):
    if state.get('opening'):
        return state['opening'].get('bounds') or state.get('bounds')
    return state.get('bounds')


def serialize_screen_map(frame, states, symbols, aspect=16 / 9, aspect_text=None, compact=False):
    """Initial rendered frame of one shot, placed from the existing screen bounds.

    ``compact`` folds consecutive empty cells into ``.n`` and lists the visibility codes
    without repeating names that the ENTITY REGISTRY already states uniquely. The grid
    resolution, the cells and the classification are unchanged.
    """
    columns = SCREEN_COLUMNS
    rows = max(2, int(round(columns / float(aspect)))) if aspect else SCREEN_BASE_ROWS
    grid = _Grid(0.0, 0.0, 1.0, columns, rows)

    for key, state in states.items():
        kind = _screen_kind(state)
        if kind not in ('raster', 'proxy', 'reference'):
            continue
        bounds = _screen_bounds(state)
        if not bounds or not all(math.isfinite(float(value)) for value in bounds):
            continue
        centre_x = max(0.0, min(1.0, (float(bounds[0]) + float(bounds[2])) / 2))
        centre_y = max(0.0, min(1.0, (float(bounds[1]) + float(bounds[3])) / 2))
        col = min(columns - 1, max(0, int(centre_x * columns)))
        row = min(rows - 1, max(0, int(centre_y * rows)))
        symbol = symbols.entry(key) or SymbolEntry(str(key), str(key), 0, 'O', 'object', str(key))
        grid.add(symbol, row, col)

    grouped = {name: [] for _, name in _VISIBILITY_TITLES}
    for key, state in states.items():
        kind = _screen_kind(state)
        if compact:
            # Identity is already unique in ENTITY REGISTRY; the code alone is unambiguous.
            grouped[_KIND_TITLES.get(kind, 'UNRESOLVED')].append(symbols.code(key))
        else:
            grouped[_KIND_TITLES.get(kind, 'UNRESOLVED')].append(f'{symbols.code(key)}={symbols.label(key)}')

    shot_id = frame.get('shot_id') or ''
    lines = ['SCREEN MAP', f'SHOT={shot_id}', f'FRAME={frame.get("frame_index")}',
             f'TIME={_time(frame.get("time_s") or 0.0)}', f'GRID={grid.cols}x{grid.rows}',
             'RIGHT=+X', 'DOWN=+Y', f'EMPTY={EMPTY_CELL}', f'SHARED_CELL={SHARED_CELL}']
    if aspect_text:
        lines.append(f'ASPECT={aspect_text}')
    lines.append('SCREEN CELLS place projected bounds centres; they are not silhouettes and do not prove physical overlap.')
    if compact:
        lines.append(f'DOTS=n means n consecutive {EMPTY_CELL} cells; every other token is one cell.')
    lines.extend(grid.lines(run_length=compact))
    for _, title in _VISIBILITY_TITLES:
        items = sorted(grouped[title])
        if items:
            lines.append(f'{title}: ' + ', '.join(items))
    if not any(grouped.values()):
        lines.append('NO REGISTERED ENTITY IN THIS FRAME.')
    lines.append('[/SCREEN MAP]')
    return lines


# --- one SSM block ----------------------------------------------------------------------------------------------------

def serialize(analysis, ids, entities, cardinal, relations, staging, symbols=None):
    """Build the SSM block inserted after CHARACTER STAGING and before SHOT COMPOSITIONS."""
    symbols = symbols or build_symbol_registry(analysis)
    lines = ['[SPATIAL SYMBOLIC MAP v1.0]']
    lines.extend(PREAMBLE)
    lines.extend(serialize_registry(analysis, symbols, ids))
    lines.extend(serialize_world_map(analysis, symbols, ids, cardinal))
    lines.extend(serialize_relation_graph(relations, staging, symbols, cardinal,
                                          entities=entities, ids=ids))
    lines.append('[/SPATIAL SYMBOLIC MAP]')
    return lines
