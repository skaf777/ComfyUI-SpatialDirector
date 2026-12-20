"""Plan spatial groups from resolved SSM facts.

`plan_spatial` realizes the strict fact preview.  `plan_composition` adds the
group-based layer used by the experimental candidate: camera setups, station
rows, anchor equipment and architecture.  It never re-measures the scene.
"""
from dataclasses import dataclass
from decimal import Decimal
import re
from .ir import TakeFacts


@dataclass(frozen=True)
class StationMember:
    entity_id: str
    fraction: Decimal | None
    body_direction: str | None
    fact_ids: tuple[str, ...]


@dataclass(frozen=True)
class StationGroup:
    parent_id: str
    side: str
    axis: str | None
    members: tuple[StationMember, ...]
    mutual_pairs: tuple[tuple[str, str], ...]
    fact_ids: tuple[str, ...]


@dataclass(frozen=True)
class ScreenMember:
    entity_id: str
    picture: int | None
    bounds: tuple
    fact_id: str


@dataclass(frozen=True)
class ShotCast:
    shot_id: str
    start_s: Decimal
    members: tuple[ScreenMember, ...]


@dataclass(frozen=True)
class ShotObjects:
    shot_id: str
    start_s: Decimal
    anchor_id: str
    members: tuple
    source_lines: tuple[str, ...]


@dataclass(frozen=True)
class ShotAxis:
    shot_id: str
    anchor_id: str
    kind: str
    start_xy: tuple | None
    end_xy: tuple | None
    direction: str | None
    evidence_line: int


@dataclass(frozen=True)
class WorldGroup:
    parent_id: str
    axis: str | None
    above: tuple[str, ...]
    inside: tuple[str, ...]
    order: tuple[str, ...]
    order_direction: str | None
    fact_ids: tuple[str, ...]


@dataclass(frozen=True)
class WallRelation:
    first: str
    second: str
    parallel: bool
    perpendicular: bool
    gap_m: Decimal | None
    fact_ids: tuple[str, ...]


@dataclass(frozen=True)
class SpatialPlan:
    stations: tuple[StationGroup, ...]
    casts: tuple[ShotCast, ...]
    world_groups: tuple[WorldGroup, ...]
    objects: tuple[ShotObjects, ...]
    projected_axes: tuple[ShotAxis, ...]
    wall_relations: tuple[WallRelation, ...]
    entity_names: tuple[tuple[str, str], ...]
    limitations: tuple[str, ...]


def plan_spatial(facts: TakeFacts) -> SpatialPlan:
    stations = {}
    fractions = {}
    directions = {}
    axes = {}
    along = {}
    for fact in facts.facts:
        if fact.relation not in ('NEAR_LONG_SIDE', 'ALONG_FRACTION', 'BODY_DIRECTION',
                                 'LONG_AXIS', 'BODY_FACING_ALONG'):
            continue
        args, value = fact.value
        if fact.relation == 'NEAR_LONG_SIDE':
            person, parent, side = args
            stations.setdefault((parent, side), {})[person] = fact.id
        elif fact.relation == 'ALONG_FRACTION':
            fractions[args[:2]] = (args[2], fact.id)
        elif fact.relation == 'BODY_DIRECTION':
            directions[args[0]] = (args[1], fact.id)
        elif fact.relation == 'LONG_AXIS':
            axes[args[0]] = (value, fact.id)
        elif fact.relation == 'BODY_FACING_ALONG':
            along[args] = fact.id
    result = []
    for (parent, side), people in sorted(stations.items()):
        members = []
        for person, station_id in people.items():
            fraction, fraction_id = fractions.get((person, parent), (None, None))
            direction, direction_id = directions.get(person, (None, None))
            ids = tuple(x for x in (station_id, fraction_id, direction_id) if x)
            members.append(StationMember(person, fraction, direction, ids))
        members.sort(key=lambda member: (member.fraction is None,
                                         member.fraction if member.fraction is not None else Decimal(0),
                                         member.entity_id))
        pairs = []
        pair_facts = []
        for index, person in enumerate(members):
            for other in members[index + 1:]:
                forward = along.get((person.entity_id, other.entity_id, parent))
                reverse = along.get((other.entity_id, person.entity_id, parent))
                if forward and reverse:
                    pairs.append((person.entity_id, other.entity_id))
                    pair_facts.extend((forward, reverse))
        axis, axis_fact = axes.get(parent, (None, None))
        evidence = tuple(x for member in members for x in member.fact_ids) + tuple(pair_facts)
        if axis_fact:
            evidence += (axis_fact,)
        result.append(StationGroup(parent, side, axis, tuple(members), tuple(pairs), evidence))
    pictures = {entity.source_id: entity.picture for entity in facts.entities}
    casts = []
    for shot in facts.shots:
        members = [ScreenMember(f.subjects[0], pictures[f.subjects[0]], f.value, f.id)
                   for f in facts.facts if f.relation == 'CHARACTER_BOUNDS' and f.shot_id == shot.id]
        members.sort(key=lambda member: (member.bounds[0][1], member.entity_id))
        casts.append(ShotCast(shot.id, shot.start_s, tuple(members)))
    parents = {}
    orders = []
    for fact in facts.facts:
        if fact.relation in ('ABOVE_BOUNDS', 'INSIDE_BOUNDS'):
            (child, parent), _ = fact.value
            data = parents.setdefault(parent, {'above': [], 'inside': [], 'fact_ids': []})
            data['above' if fact.relation == 'ABOVE_BOUNDS' else 'inside'].append(child)
            data['fact_ids'].append(fact.id)
        elif fact.relation.startswith('ORDER_'):
            args, _ = fact.value
            orders.append((fact.relation, args, fact.id))
    world_groups = []
    for parent, data in sorted(parents.items()):
        candidates = [order for order in orders if set(order[1]) <= set(data['above'])
                      and sum(set(order[1]) <= set(other['above']) for other in parents.values()) == 1
                      and order[0] in ('ORDER_WEST_TO_EAST', 'ORDER_EAST_TO_WEST',
                                       'ORDER_NORTH_TO_SOUTH', 'ORDER_SOUTH_TO_NORTH')]
        # Multiple reported orders may use different axes. Do not select one arbitrarily.
        order = candidates[0] if len(candidates) == 1 else None
        axis, axis_fact = axes.get(parent, (None, None))
        if axis not in ('EAST_WEST', 'WEST_EAST', 'NORTH_SOUTH', 'SOUTH_NORTH'):
            axis, axis_fact = None, None
        ids = tuple(data['fact_ids']) + ((axis_fact,) if axis_fact else ())
        if order:
            ids += (order[2],)
        world_groups.append(WorldGroup(parent, axis, tuple(data['above']), tuple(data['inside']),
                                       order[1] if order else (), order[0] if order else None, ids))
    children = {}
    for group in world_groups:
        for child in group.above + group.inside:
            children.setdefault(child, []).append(group.parent_id)
    def anchor_for(entity_id):
        current = entity_id
        visited = set()
        while current in children and len(children[current]) == 1:
            if current in visited:
                return entity_id
            visited.add(current)
            current = children[current][0]
        return current

    screen_groups = []
    projected_axes = []
    by_name = {entity.name: entity.source_id for entity in facts.entities}
    anchors = sorted(by_name, key=len, reverse=True)
    for shot in facts.shots:
        scoped = [f for f in facts.facts if f.relation == 'OBJECT_SCREEN_BOUNDS' and f.shot_id == shot.id]
        grouped = {}
        for fact in scoped:
            grouped.setdefault(anchor_for(fact.subjects[0]), []).append(fact)
        for anchor, members in sorted(grouped.items()):
            members.sort(key=lambda f: (f.subjects[0] != anchor, f.value[1][0][1], f.subjects[0]))
            source_lines = dict(shot.lines)
            screen_groups.append(ShotObjects(shot.id, shot.start_s, anchor, tuple(members),
                                             tuple(source_lines[f.evidence_lines[0]] for f in members)))
        for number, line in shot.lines:
            name = next((name for name in anchors if line.startswith('The ' + name + ' ') and
                         ('top-surface axis' in line)), None)
            if name is None:
                continue
            if 'axis lies entirely outside the real frame' in line:
                projected_axes.append(ShotAxis(shot.id, by_name[name], 'outside', None, None, None, number))
                continue
            match = re.search(r'from X ([-\d.]+)%, Y ([-\d.]+)% \(nearer\) to X ([-\d.]+)%, Y ([-\d.]+)% \(farther\), '
                              r'running roughly .*?toward screen-(left|right)', line)
            kind = 'inside'
            if not match:
                match = re.search(r'enters the real frame at X ([-\d.]+)%, Y ([-\d.]+)% and runs roughly .*?toward screen-(left|right) '
                                  r'to X ([-\d.]+)%, Y ([-\d.]+)% \(farther end\)', line)
                kind = 'enters'
                if match:
                    x1, y1, direction, x2, y2 = match.groups()
            else:
                x1, y1, x2, y2, direction = match.groups()
            if match:
                projected_axes.append(ShotAxis(shot.id, by_name[name], kind,
                                               (Decimal(x1), Decimal(y1)), (Decimal(x2), Decimal(y2)),
                                               direction, number))
    walls = {}
    for fact in facts.facts:
        if fact.relation not in ('PARALLEL', 'PERPENDICULAR', 'WALL_GAP'):
            continue
        args, _ = fact.value
        pairs = [(args[0], args[1])] if fact.relation == 'WALL_GAP' else [(args[0], other) for other in args[1:]]
        for first, second in pairs:
            pair = tuple(sorted((first, second)))
            value = walls.setdefault(pair, {'parallel': False, 'perpendicular': False, 'gap': None, 'ids': []})
            if fact.relation == 'PARALLEL':
                value['parallel'] = True
            elif fact.relation == 'PERPENDICULAR':
                value['perpendicular'] = True
            else:
                value['gap'] = args[2]
            value['ids'].append(fact.id)
    wall_relations = tuple(WallRelation(*pair, value['parallel'], value['perpendicular'],
                                        value['gap'], tuple(value['ids']))
                           for pair, value in sorted(walls.items()))
    return SpatialPlan(tuple(result), tuple(casts), tuple(world_groups), tuple(screen_groups),
                       tuple(projected_axes), wall_relations,
                       tuple((e.source_id, e.name) for e in facts.entities), facts.limitations + (
        'World, camera, visibility, movement, and shot planning are not implemented.',))


# ---------------------------------------------------------------------------
# Compositional planning.
#
# The unit is a group of spatially related entities, not a single fact:
# a camera setup, a row of people on one long side, the equipment carried by
# one anchor, and the architecture behind it.  Everything below is read from
# the already resolved V4 package; it never re-projects, re-renders or invents
# a relation.  Unparsed detail stays visible as a limitation.
# ---------------------------------------------------------------------------

_WORLD_DIRECTIONS = ('north', 'south', 'east', 'west')
_SIDE_WORDS = {'north': 'northern', 'south': 'southern', 'east': 'eastern', 'west': 'western'}


@dataclass(frozen=True)
class CameraMove:
    start_s: Decimal
    end_s: Decimal
    distance_m: Decimal | None
    toward: str | None
    fov_from: Decimal | None
    fov_to: Decimal | None
    subject_id: str | None
    subject_from: Decimal | None
    subject_to: Decimal | None
    turn_deg: int | None
    turn_toward: str | None
    static: bool
    fact_id: str


@dataclass(frozen=True)
class CameraSetup:
    shot_id: str
    kind: str | None
    direction: str | None
    anchor_parent: str | None
    anchor_where: str | None
    anchor_end: str | None
    anchor_side: str | None
    footprint_m: Decimal | None
    centre_m: Decimal | None
    height_m: Decimal | None
    above_top_m: Decimal | None
    subject_id: str | None
    subject_side: str | None
    subject_angle: str | None
    subject_offset: int | None
    eye_distance: Decimal | None
    eye_offset: Decimal | None
    fov_from: Decimal | None
    fov_to: Decimal | None
    basis_x: Decimal | None
    basis_z: Decimal | None
    axis_relation: str | None
    axis_angle: int | None
    axis_parent: str | None
    correction_m: Decimal | None
    moves: tuple[CameraMove, ...]
    line: int


@dataclass(frozen=True)
class CharacterView:
    entity_id: str
    picture: int | None
    x0: Decimal
    x1: Decimal
    y0: Decimal
    y1: Decimal
    height: Decimal
    bounds_lt: tuple[bool, bool, bool, bool, bool]
    centre_depth: Decimal | None
    surface_depth: tuple | None
    side: str | None
    angle: str | None
    offset_deg: int | None
    screen_direction: str | None
    body: str | None
    facing_id: str | None
    facing_relation: str | None
    facing_parent: str | None
    parts: tuple[str, ...]
    visible_parts: tuple[str, ...]
    hidden_parts: tuple[str, ...]
    boundary_parts: tuple[str, ...]
    beyond_parts: tuple[str, ...]
    unresolved_parts: tuple[str, ...]
    occluder_ids: tuple[str, ...]
    visible_fraction: Decimal | None
    continues: tuple[str, ...]
    fact_id: str
    line: int


@dataclass(frozen=True)
class ObjectView:
    entity_id: str
    raster: bool
    x0: Decimal
    x1: Decimal
    y0: Decimal
    y1: Decimal
    bounds_lt: tuple[bool, bool, bool, bool]
    depth_kind: str | None
    depth_from: Decimal | None
    depth_to: Decimal | None
    visible_area: Decimal | None
    visible_fraction: Decimal | None
    occluder_ids: tuple[str, ...]
    continues: tuple[str, ...]
    fact_id: str
    line: int


@dataclass(frozen=True)
class OpeningView:
    entity_id: str
    x0: Decimal
    x1: Decimal
    y0: Decimal
    y1: Decimal
    beyond: tuple[tuple[str, Decimal, Decimal], ...]
    line: int


@dataclass(frozen=True)
class OffscreenView:
    entity_id: str
    status: object
    detail: str
    depth_m: Decimal | None
    line: int


@dataclass(frozen=True)
class ScaleChange:
    entity_id: str
    start_height: Decimal
    end_height: Decimal
    line: int


@dataclass(frozen=True)
class VisibilityChange:
    at_s: Decimal
    entity_id: str
    status: object
    visible_area: Decimal | None
    line: int


@dataclass(frozen=True)
class ProjectedAxis:
    entity_id: str
    kind: str
    near_xy: tuple[Decimal, Decimal] | None
    far_xy: tuple[Decimal, Decimal] | None
    direction: str | None
    line: int
    orientation: str | None = None
    vertical_direction: str | None = None


@dataclass(frozen=True)
class ShotView:
    shot_id: str
    start_s: Decimal
    end_s: Decimal
    camera: CameraSetup
    characters: tuple[CharacterView, ...]
    objects: tuple[ObjectView, ...]
    zones: tuple[tuple[str, tuple[str, ...]], ...]
    axis: ProjectedAxis | None
    opening: OpeningView | None
    offscreen: tuple[OffscreenView, ...]
    scale_changes: tuple[ScaleChange, ...]
    visibility_changes: tuple[VisibilityChange, ...]
    lines: tuple[tuple[int, str], ...]


@dataclass(frozen=True)
class ObjectGeometry:
    entity_id: str
    width_m: Decimal | None
    depth_m: Decimal | None
    height_m: Decimal | None
    centre: tuple[Decimal, Decimal] | None
    top_m: Decimal | None
    long_axis: str | None
    placement: str | None


@dataclass(frozen=True)
class ScenePlan:
    anchor_id: str | None
    order: tuple[str, ...]
    order_direction: str | None
    axis: str | None
    above: tuple[str, ...]
    inside: tuple[tuple[str, str], ...]
    parent_of: tuple[tuple[str, str], ...]
    wall_children: tuple[tuple[str, tuple[str, ...]], ...]
    geometry: tuple[ObjectGeometry, ...]
    stations: tuple[StationGroup, ...]
    wall_relations: tuple[WallRelation, ...]
    nearest: tuple[tuple[str, str, Decimal], ...]
    wall_distance: tuple[tuple[str, str, str, Decimal], ...]
    station_details: tuple[tuple[str, str, Decimal, Decimal], ...]
    row_gaps: tuple[tuple[tuple[str, ...], Decimal], ...]
    links: tuple[tuple[str, str, Decimal], ...]
    instruments: tuple[tuple[str, Decimal, str | None], ...]
    world_fact_ids: tuple[str, ...]
    walls: tuple[str, ...]
    passes: tuple[str, ...]


@dataclass(frozen=True)
class CompositionPlan:
    scene: ScenePlan
    shots: tuple[ShotView, ...]
    entity_names: tuple[tuple[str, str], ...]
    limitations: tuple[str, ...]


_GROUND = re.compile(
    r'^Camera ground projection is at the (?P<parent>.+?)\'s (?P<where>.+?), '
    r'(?P<footprint>[\d.]+) m from its footprint, (?P<centre>[\d.]+) m from its centre in plan; '
    r'(?P<height>[\d.]+) m above the floor\.')
_ABOVE_CAMERA = re.compile(
    r'^Camera stands above the (?P<parent>.+?) footprint, (?P<height>[\d.]+) m above its top surface\.')
_CAMERA_AT = re.compile(r'^The camera is at the (?P<parent>.+?)\'s (?P<where>.+?)\.$')
_VIEWS = re.compile(
    r'^Views (?P<name>.+?) from (?:their|the character\'s) '
    r'(?P<side>anatomical left|anatomical right|left|right|front|rear) side, '
    r'(?P<angle>[a-z -]+?)(?: \((?P<offset><\d+|\d+)° from their facing\))?; '
    r'camera (?P<eye>[\d.]+) m from their eye, (?P<delta>[\d.]+) m (?:above|below) eye level; '
    r'camera height (?P<height>-?[\d.]+) m (?:above the floor|in world coordinates \(Y\)|relative to surface Y=0)\.')
_DIRECTION = re.compile(r'^Camera looks toward (?P<direction>[a-z-]+);')
_BASIS = re.compile(
    r'world \+X \(east\) has a screen-(?:left|right) camera-basis component '
    r'\((?P<x>-?[\d.]+)\); world \+Z \(south\) has a screen-(?:left|right) '
    r'camera-basis component \((?P<z>-?[\d.]+)\)')
_FOV = re.compile(r'^Vertical field of view: (?P<first>[\d.]+)°(?: to (?P<second>[\d.]+)°)?\.')
_AXIS = re.compile(r'^The camera looks (?P<relation>along|diagonally to) the (?P<parent>.+?) long axis'
                   r'(?: \((?P<angle>\d+)°\))?\.')
_CORRECTION = re.compile(
    r'^The authored camera was corrected to keep the subject visible: moved (?P<distance>[\d.]+) m'
    r'(?: and FOV changed from [\d.]+° to [\d.]+°)?\.')
_MOVE = re.compile(
    r'^(?P<start>[\d.]+)–(?P<end>[\d.]+): camera '
    r'(?:moves (?P<distance>[\d.]+) m toward (?P<toward>[a-z-]+) from X (?P<x0>[-\d.]+), Z (?P<z0>[-\d.]+) '
    r'to X (?P<x1>[-\d.]+), Z (?P<z1>[-\d.]+) m|remains static)'
    r'(?P<tail>.*)\.$')
_MOVE_TAIL = re.compile(r'FOV (?:narrows|widens) from (?P<from>[\d.]+)° to (?P<to>[\d.]+)°')
_MOVE_SUBJECT = re.compile(r'camera-to-(?P<name>.+?) distance (?P<from>[\d.]+) m to (?P<to>[\d.]+) m')
_MOVE_TURN = re.compile(r'view direction turns (?P<deg>\d+)° toward (?P<toward>[a-z-]+)')
_SCALE = re.compile(r'^- (?P<name>.+?) apparent height (?P<from>[\d.]+)% to (?P<to>[\d.]+)% of frame\.$')
_CHARACTER_DETAIL = re.compile(
    r'^(?:camera centre depth (?P<centre>[\d.]+) m\. )?'
    r'(?:Visible body surface depth (?P<surface0>[\d.]+)–(?P<surface1>[\d.]+) m\. )?'
    r"Camera sees the character's (?P<side>front|rear|anatomical left|anatomical right) side, "
    r'(?P<angle>[a-z -]+), (?P<offset><\d+|\d+)° from their facing; '
    r'body screen direction: (?P<screen>toward (?:the camera|screen-left|screen-right)|'
    r'away from the camera)\. '
    r'Body: (?P<body>north|south|east|west)'
    r'(?:, facing (?P<facing>.+?) (?P<relation>across|along) the (?P<parent>.+?))?\. '
    r'(?P<parts>.*)$')
_HIDDEN_LINE = re.compile(r'Partly hidden by (?P<names>.+?)\.')
_FRACTION_LINE = re.compile(r'About (?P<fraction>[\d.]+)% of the projected area is visible\.')
_CONTINUES_LINE = re.compile(r'The body continues beyond the (?P<edges>.+?) edges?\.')
_OBJECT_AREA = re.compile(r'visible area (?P<area><[\d.]+|[\d.]+)% of frame')
_OBJECT_FRACTION = re.compile(r'(?P<fraction>[\d.]+)% of projected area visible')
_OBJECT_HIDDEN = re.compile(r'partly hidden by (?P<names>.+?)(?:;|\.)')
_OBJECT_CONTINUES = re.compile(r'continues beyond the (?P<edges>.+?) edges?(?:;|\.)')
_OPENING = re.compile(
    r'^- (?P<name>.+?): approximate projected plane occupying .*?'
    r'\(horizontal (?P<x0><[\d.]+|[\d.]+)%–(?P<x1><[\d.]+|[\d.]+)% of frame width; '
    r'vertical (?P<y0><[\d.]+|[\d.]+)%–(?P<y1><[\d.]+|[\d.]+)% of frame height\)\.$')
_BEYOND = re.compile(r'(?:wall surface |objects )?(?P<name>.+?) \((?P<from>[\d.]+)–(?P<to>[\d.]+) m deeper')
_VISIBILITY_DEPTH = re.compile(r'camera centre depth ([\d.]+) m')
_FOOTPRINT = re.compile(
    r'^(?P<name>.+?): (?P<width>[\d.]+) m × (?P<depth>[\d.]+) m footprint, (?P<height>[\d.]+) m high; '
    r'centre X (?P<x>[-\d.]+), Z (?P<z>[-\d.]+) m(?:; (?P<rest>.+))?$')
_PLACEMENT = re.compile(r'^Near the wall: (?P<placement>.+)\.$')
_INSTRUMENT = re.compile(r'^\s*-\s+(?P<name>.+?):\s*(?P<along>\d+)% along;\s*(?P<lateral>[^;]+);')
_AXIS_INSIDE = re.compile(
    r'^The (?P<name>.+?) top-surface axis lies within the real frame from '
    r'X (?P<x0>[\d.]+)%, Y (?P<y0>[\d.]+)% \(nearer\) to '
    r'X (?P<x1>[\d.]+)%, Y (?P<y1>[\d.]+)% \(farther\), '
    r'running (?P<direction>.+?)[;.]', re.I)
_AXIS_CROSSES = re.compile(
    r'^The (?P<name>.+?) top-surface axis crosses the real frame from '
    r'X (?P<x0>[\d.]+)%, Y (?P<y0>[\d.]+)% to '
    r'X (?P<x1>[\d.]+)%, Y (?P<y1>[\d.]+)%, '
    r'running (?P<direction>.+?)[;.]', re.I)
_AXIS_ENTERS = re.compile(
    r'^The (?P<name>.+?) top-surface axis enters the real frame at '
    r'X (?P<x0>[\d.]+)%, Y (?P<y0>[\d.]+)% and runs '
    r'(?P<direction>.+?) to X (?P<x1>[\d.]+)%, Y (?P<y1>[\d.]+)% \(farther end\)[;.]', re.I)
_AXIS_LEAVES = re.compile(
    r'^The (?P<name>.+?) top-surface axis starts at '
    r'X (?P<x0>[\d.]+)%, Y (?P<y0>[\d.]+)% \(nearer end\) and leaves the real frame at '
    r'X (?P<x1>[\d.]+)%, Y (?P<y1>[\d.]+)%, running (?P<direction>.+?)[;.]', re.I)
_AXIS_OUTSIDE = re.compile(
    r'^The (?P<name>.+?) top-surface axis lies entirely outside the real frame[;.]', re.I)
_VALUE_PART = re.compile(r', (?=)')


def _decimal(token):
    if token is None:
        return None
    return Decimal(str(token).lstrip('<'))


def _bound(token):
    return ('lt' if token.startswith('<') else 'exact', Decimal(token.lstrip('<')))


def _resolve(text, entities, prefix=''):
    text = text.strip()
    if prefix and text.startswith(prefix):
        text = text[len(prefix):].strip()
    matches = [entity for entity in entities if entity.name == text]
    if matches:
        return matches[0]
    matches = [entity for entity in entities if text.startswith(entity.name)]
    if matches:
        return max(matches, key=lambda entity: len(entity.name))
    matches = [entity for entity in entities if entity.name in text]
    return max(matches, key=lambda entity: len(entity.name)) if matches else None


def _resolve_list(text, entities):
    found = []
    for chunk in text.split(', '):
        entity = _resolve(chunk, entities)
        if entity is not None:
            found.append(entity.source_id)
    return tuple(found)


def _parse_camera(shot, entities):
    by_line = dict(shot.lines)
    kind = direction = None
    anchor_parent = anchor_where = anchor_end = anchor_side = None
    footprint = centre = height = None
    above_top = None
    subject_id = subject_side = subject_angle = None
    subject_offset = eye_distance = eye_offset = None
    fov_from = fov_to = None
    basis_x = basis_z = None
    axis_relation = None
    axis_angle = None
    axis_parent = None
    correction = None
    line_number = shot.evidence_line
    for number, text in shot.lines:
        match = re.fullmatch(r'Composition: (?P<kind>group view|single-character view)\.', text)
        if match:
            kind = match['kind']
            line_number = number
            continue
        match = _DIRECTION.match(text)
        if match:
            direction = match['direction']
            basis = _BASIS.search(text)
            if basis:
                basis_x = Decimal(basis['x'])
                basis_z = Decimal(basis['z'])
            continue
        match = _GROUND.match(text)
        if match:
            parent = _resolve(match['parent'], entities)
            anchor_parent = parent.source_id if parent else None
            where = match['where']
            corner = re.fullmatch(r'corner sector toward the (\w+) end and the (\w+) side', where)
            if corner:
                anchor_where = 'corner'
                anchor_end, anchor_side = corner.groups()
            else:
                anchor_where = 'end'
                anchor_end = where[:-len(' end')] if where.endswith(' end') else where
            footprint = _decimal(match['footprint'])
            centre = _decimal(match['centre'])
            height = _decimal(match['height'])
            continue
        match = _ABOVE_CAMERA.match(text)
        if match:
            parent = _resolve(match['parent'], entities)
            anchor_parent = parent.source_id if parent else None
            anchor_where = 'above'
            above_top = _decimal(match['height'])
            continue
        match = _CAMERA_AT.match(text)
        if match:
            parent = _resolve(match['parent'], entities)
            anchor_parent = parent.source_id if parent else None
            where = match['where']
            corner = re.fullmatch(r'corner sector toward the (\w+) end and the (\w+) side', where)
            if corner:
                anchor_where = 'corner'
                anchor_end, anchor_side = corner.groups()
            else:
                anchor_where = 'end'
                anchor_end = where[:-len(' end')] if where.endswith(' end') else where
            continue
        match = _VIEWS.match(text)
        if match:
            subject = _resolve(match['name'], entities)
            subject_id = subject.source_id if subject else None
            subject_side = match['side']
            subject_angle = match['angle'].strip()
            subject_offset = int(match['offset'].lstrip('<')) if match['offset'] else None
            eye_distance = _decimal(match['eye'])
            eye_offset = _decimal(match['delta'])
            height = _decimal(match['height'])
            continue
        height_match = re.search(r'(?:Camera height |camera height |Camera is )(-?[\d.]+) m (?:in world coordinates \(Y\)|relative to surface Y=0|above the floor)', text)
        if height_match:
            height = _decimal(height_match.group(1))
        match = _FOV.match(text)
        if match:
            fov_from = _decimal(match['first'])
            fov_to = _decimal(match['second'])
            continue
        match = _AXIS.match(text)
        if match:
            parent = _resolve(match['parent'], entities)
            axis_parent = parent.source_id if parent else None
            axis_relation = match['relation']
            axis_angle = int(match['angle']) if match['angle'] else None
            continue
        match = _CORRECTION.match(text)
        if match:
            correction = _decimal(match['distance'])
    moves = []
    movement = False
    for number, text in shot.lines:
        if text == 'MOVEMENT AND CHANGES':
            movement = True
            continue
        if text == 'SCREEN MAP':
            movement = False
        if not movement:
            continue
        match = _MOVE.match(text)
        if match:
            tail = match['tail']
            fov = _MOVE_TAIL.search(tail)
            sub = _MOVE_SUBJECT.search(tail)
            turn = _MOVE_TURN.search(tail)
            subject = _resolve(sub['name'], entities) if sub else None
            moves.append(CameraMove(
                Decimal(match['start']), Decimal(match['end']),
                _decimal(match['distance']), match['toward'],
                _decimal(fov['from']) if fov else None, _decimal(fov['to']) if fov else None,
                subject.source_id if subject else None,
                _decimal(sub['from']) if sub else None, _decimal(sub['to']) if sub else None,
                int(turn['deg']) if turn else None, turn['toward'] if turn else None,
                match['toward'] is None, f'L{number}'))
    return CameraSetup(shot.id, kind, direction, anchor_parent, anchor_where, anchor_end,
                       anchor_side, footprint, centre, height, above_top, subject_id, subject_side,
                       subject_angle, subject_offset, eye_distance, eye_offset, fov_from,
                       fov_to, basis_x, basis_z, axis_relation, axis_angle, axis_parent,
                       correction, tuple(moves), line_number)


def _parse_parts(parts):
    visible, hidden, boundary, beyond, unresolved = [], [], [], [], []
    for piece in (part.strip() for part in parts.split('. ')[0].split(';') if part.strip()):
        piece = piece.rstrip('.').strip()
        for suffix, target in ((' visible to the frame boundary', boundary),
                               (' visible', visible),
                               (' partly or fully hidden', hidden),
                               (' beyond the frame', beyond),
                               (' unresolved at the raster crop', unresolved)):
            if piece.endswith(suffix):
                target.append(piece[:-len(suffix)].strip())
                break
    return (tuple(visible), tuple(hidden), tuple(boundary), tuple(beyond), tuple(unresolved))


def _parse_character(fact, source, entities):
    match = re.search(r'apparent height [\d.]+% of frame; (?P<rest>.+)$', source)
    rest = match['rest'] if match else ''
    detail = _CHARACTER_DETAIL.match(rest)
    values = fact.value
    x0, x1, y0, y1, height = (value for _, value in values)
    flags = tuple(bound == 'lt' for bound, _ in values)
    if detail is None:
        return CharacterView(fact.subjects[0], None, x0, x1, y0, y1, height, flags,
                             None, None,
                             None, None, None, None, None, None, None, None, (), (), (),
                             (), (), (), (), None, (), fact.id, fact.evidence_lines[0])
    parts = _parse_parts(detail['parts'])
    occluders = _HIDDEN_LINE.search(detail['parts'])
    fraction = _FRACTION_LINE.search(detail['parts'])
    continues = _CONTINUES_LINE.search(detail['parts'])
    facing = _resolve(detail['facing'], entities) if detail['facing'] else None
    parent = _resolve(detail['parent'], entities) if detail['parent'] else None
    return CharacterView(
        fact.subjects[0], None, x0, x1, y0, y1, height, flags,
        _decimal(detail['centre']),
        (_decimal(detail['surface0']), _decimal(detail['surface1'])) if detail['surface0'] else None,
        detail['side'], detail['angle'].strip(), int(detail['offset'].lstrip('<')),
        detail['screen'], detail['body'], facing.source_id if facing else None,
        detail['relation'], parent.source_id if parent else None,
        parts[0] + parts[1] + parts[2] + parts[3] + parts[4],
        parts[0], parts[1], parts[2], parts[3], parts[4],
        _resolve_list(occluders['names'], entities) if occluders else (),
        _decimal(fraction['fraction']) if fraction else None,
        tuple(part.strip() for part in continues['edges'].split(', ')) if continues else (),
        fact.id, fact.evidence_lines[0])


def _parse_object(fact, source, entities):
    status, bounds, depth = fact.value
    x0, x1, y0, y1 = (item[1] for item in bounds)
    flags = tuple(item[0] == 'lt' for item in bounds)
    area = _OBJECT_AREA.search(source)
    fraction = _OBJECT_FRACTION.search(source)
    hidden = _OBJECT_HIDDEN.search(source)
    continues = _OBJECT_CONTINUES.search(source)
    depth_kind = depth_from = depth_to = None
    if depth:
        depth_kind, values = depth
        depth_from = values[0][1]
        depth_to = values[1][1] if len(values) > 1 else values[0][1]
    return ObjectView(fact.subjects[0], status == 'visible_raster', x0, x1, y0, y1, flags,
                      depth_kind, depth_from, depth_to,
                      _decimal(area['area']) if area else None,
                      _decimal(fraction['fraction']) if fraction else None,
                      _resolve_list(hidden['names'], entities) if hidden else (),
                      tuple(part.strip() for part in continues['edges'].split(', ')) if continues else (),
                      fact.id, fact.evidence_lines[0])


def _parse_openings(shot, entities):
    by_line = dict(shot.lines)
    openings = []
    for number, text in shot.lines:
        match = _OPENING.match(text)
        if not match:
            continue
        entity = _resolve(match['name'], entities)
        if entity is None:
            continue
        beyond = []
        following = by_line.get(number + 1, '')
        if following.strip().startswith('Surfaces observed beyond the plane'):
            matches = list(re.finditer(r'(?P<from>[\d.]+)–(?P<to>[\d.]+) m deeper', following))
            for index, found in enumerate(matches):
                start = 0 if index == 0 else matches[index - 1].end()
                head = following[start:found.start()]
                head = re.sub(r'^[;,]\s*(?:objects\s+)?', '', head.strip())
                head = re.sub(r'^(?:wall surface |objects )', '', head).rstrip('(').strip()
                candidates = [entity for entity in entities if entity.name in head]
                if candidates:
                    target = max(candidates, key=lambda entity: head.rfind(entity.name) + len(entity.name))
                    beyond.append((target.source_id, _decimal(found['from']), _decimal(found['to'])))
        openings.append(OpeningView(entity.source_id, _bound(match['x0'])[1], _bound(match['x1'])[1],
                                    _bound(match['y0'])[1], _bound(match['y1'])[1],
                                    tuple(beyond), number))
    return tuple(openings)


def _axis_orientation(direction, x0, y0, x1, y1):
    """Split the V4 direction phrase into screen orientation and vertical sense."""
    low = (direction or '').lower()
    vertical = 'upward' if 'upward' in low else 'downward' if 'downward' in low else None
    screen = 'right' if 'screen-right' in low else 'left' if 'screen-left' in low else None
    if 'horizontal' in low:
        orientation = 'horizontal'
    elif 'vertical' in low:
        orientation = 'vertical'
    elif 'diagonal' in low:
        orientation = 'diagonal'
    else:
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        if dy <= Decimal('0.25') * dx:
            orientation = 'horizontal'
        elif dx <= Decimal('0.25') * dy:
            orientation = 'vertical'
        else:
            orientation = 'diagonal'
    if vertical is None and orientation != 'horizontal':
        vertical = 'upward' if y1 < y0 else 'downward' if y1 > y0 else None
    if screen is None and orientation != 'vertical':
        screen = 'right' if x1 > x0 else 'left' if x1 < x0 else None
    return orientation, vertical, screen


def _axis_from_match(entity, kind, match, line):
    x0, y0 = Decimal(match['x0']), Decimal(match['y0'])
    x1, y1 = Decimal(match['x1']), Decimal(match['y1'])
    orientation, vertical, screen = _axis_orientation(match['direction'], x0, y0, x1, y1)
    return ProjectedAxis(entity.source_id, kind, (x0, y0), (x1, y1), screen, line,
                         orientation=orientation, vertical_direction=vertical)


def _parse_axis(shot, entities):
    for number, text in shot.lines:
        match = _AXIS_OUTSIDE.match(text)
        if match:
            entity = _resolve(match['name'], entities)
            if entity is not None:
                return ProjectedAxis(entity.source_id, 'outside', None, None, None, number)
            continue
        match = _AXIS_INSIDE.match(text)
        if match:
            entity = _resolve(match['name'], entities)
            if entity is not None:
                return _axis_from_match(entity, 'inside', match, number)
            continue
        match = _AXIS_CROSSES.match(text)
        if match:
            entity = _resolve(match['name'], entities)
            if entity is not None:
                return _axis_from_match(entity, 'crosses', match, number)
            continue
        match = _AXIS_ENTERS.match(text)
        if match:
            entity = _resolve(match['name'], entities)
            if entity is not None:
                return _axis_from_match(entity, 'enters', match, number)
            continue
        match = _AXIS_LEAVES.match(text)
        if match:
            entity = _resolve(match['name'], entities)
            if entity is not None:
                return _axis_from_match(entity, 'leaves', match, number)
    return None


def _parse_zones(shot, entities):
    zones = {}
    current = None
    headers = {'FOREGROUND:': 'foreground', 'MIDGROUND:': 'midground', 'BACKGROUND:': 'background'}
    stop = {'SPANS MULTIPLE DEPTH ZONES:', 'UNCONFIRMED SURFACE DEPTH:',
            'EQUIPMENT ORDER IN THIS SHOT:', 'SPATIAL OPENINGS / REFERENCE PLANES:',
            'OFFSCREEN', 'MOVEMENT AND CHANGES', 'SCREEN MAP', 'CHARACTERS'}
    for number, text in shot.lines:
        line = text.strip()
        if line in headers:
            current = headers[line]
            continue
        if line in stop:
            current = None
            continue
        if current and line.startswith('- characters whose visible depth range intersects this zone: '):
            names = line.split(': ', 1)[1].rstrip('.')
            for name in names.split(', '):
                entity = _resolve(name, entities)
                if entity is None:
                    continue
                zones.setdefault(entity.source_id, [])
                if current not in zones[entity.source_id]:
                    zones[entity.source_id].append(current)
            continue
        match = re.match(r'^- (.+?) — spans (.+?)\.$', line)
        if match:
            entity = _resolve(match[1], entities)
            if entity is not None:
                zones.setdefault(entity.source_id, [])
                for zone in re.findall(r'foreground|midground|background', match[2]):
                    if zone not in zones[entity.source_id]:
                        zones[entity.source_id].append(zone)
    return tuple((identity, tuple(values)) for identity, values in sorted(zones.items()))


def _parse_offscreen(facts, shot_id, entities):
    notes = []
    for fact in facts.facts:
        if fact.relation != 'VISIBILITY' or fact.shot_id != shot_id:
            continue
        status, detail = fact.value
        depth = _VISIBILITY_DEPTH.search(detail)
        notes.append(OffscreenView(fact.subjects[0], status, detail,
                                   _decimal(depth[1]) if depth else None,
                                   fact.evidence_lines[0]))
    return tuple(notes)


def _parse_scene(facts):
    entities = facts.entities
    by_id = {entity.source_id: entity for entity in entities}
    above, inside, parent_of = {}, {}, {}
    order = ()
    order_direction = None
    axes = {fact.subjects[0]: fact.value[1] for fact in facts.facts if fact.relation == 'LONG_AXIS'}
    for fact in facts.facts:
        if fact.relation == 'ABOVE_BOUNDS':
            child, parent = fact.value[0]
            above.setdefault(parent, []).append(child)
            parent_of[child] = parent
        elif fact.relation == 'INSIDE_BOUNDS':
            child, parent = fact.value[0]
            inside.setdefault(parent, []).append(child)
            parent_of.setdefault(child, parent)
    anchor = max(above, key=lambda key: (len(above[key]), key)) if above else None
    if anchor is not None:
        candidates = []
        for fact in facts.facts:
            if not fact.relation.startswith('ORDER_'):
                continue
            args = fact.value[0]
            if set(args) <= set(above.get(anchor, ())):
                candidates.append((fact.relation, args, fact.id))
        if len(candidates) == 1:
            order_direction, order, _ = candidates[0]
    wall_children = {}
    for fact in facts.facts:
        if fact.relation != 'NEAR_WALL':
            continue
        child, wall, _ = fact.value[0]
        if wall not in by_id or by_id[wall].kind != 'wall':
            continue
        wall_children.setdefault(wall, []).append(child)
    geometry = {}
    placement = {}
    links = []
    instruments = []
    layout = dict(facts.source_sections).get('WORLD LAYOUT', ())
    for number, text in layout:
        stripped = text.strip()
        instrument = _INSTRUMENT.match(text)
        if instrument:
            entity = _resolve(instrument['name'], entities)
            if entity is not None:
                lateral = instrument['lateral'].strip()
                if lateral.startswith('on the centreline'):
                    lateral = None
                instruments.append((entity.source_id, Decimal(instrument['along']), lateral))
        if stripped.startswith('Adjacent equipment centres:'):
            body = stripped.split(':', 1)[1]
            for part in body.split(';'):
                relation = re.match(r'\s*(?P<first>.+?) to (?P<second>.+?) (?P<gap>[\d.]+) m', part)
                if not relation:
                    continue
                first = _resolve(relation['first'], entities)
                second = _resolve(relation['second'], entities)
                if first is not None and second is not None:
                    links.append((first.source_id, second.source_id, Decimal(relation['gap'])))
            continue
        if text.startswith('  ') or text.startswith('- '):
            continue
        match = _FOOTPRINT.match(text)
        if not match:
            continue
        entity = _resolve(match['name'], entities)
        if entity is None:
            continue
        rest = match['rest'] or ''
        axis = re.search(r'long axis along ([a-z–]+)', rest)
        top = re.search(r'(?:top at ([\d.]+) m above the floor|top Y (-?[\d.]+) m (?:in world coordinates|relative to surface Y=0))', rest)
        geometry[entity.source_id] = ObjectGeometry(
            entity.source_id, _decimal(match['width']), _decimal(match['depth']),
            _decimal(match['height']), (_decimal(match['x']), _decimal(match['z'])),
            _decimal(top[1] or top[2]) if top else None, axis[1] if axis else None, None)
    for number, text in layout:
        if not text.startswith('  '):
            continue
        match = _FOOTPRINT.match(text.strip())
        if not match:
            continue
        entity = _resolve(match['name'], entities)
        if entity is None or entity.source_id in geometry:
            continue
        rest = match['rest'] or ''
        axis = re.search(r'long axis along ([a-z–]+)', rest)
        top = re.search(r'(?:top at ([\d.]+) m above the floor|top Y (-?[\d.]+) m (?:in world coordinates|relative to surface Y=0))', rest)
        geometry[entity.source_id] = ObjectGeometry(
            entity.source_id, _decimal(match['width']), _decimal(match['depth']),
            _decimal(match['height']), (_decimal(match['x']), _decimal(match['z'])),
            _decimal(top[1] or top[2]) if top else None, axis[1] if axis else None, None)
        following = dict(layout).get(number + 1, '')
        found = _PLACEMENT.match(following.strip())
        if found:
            placement[entity.source_id] = found['placement']
    ordered_geometry = []
    for identity, item in sorted(geometry.items()):
        ordered_geometry.append(ObjectGeometry(item.entity_id, item.width_m, item.depth_m,
                                               item.height_m, item.centre, item.top_m,
                                               item.long_axis, placement.get(identity)))
    stations = plan_spatial(facts).stations
    wall_relations = plan_spatial(facts).wall_relations
    nearest = []
    for fact in facts.facts:
        if fact.relation == 'CHARACTER_NEAREST':
            first, second, distance = fact.value[0]
            nearest.append((first, second, distance))
    wall_distance = []
    station_details = []
    row_gaps = []
    staging = dict(facts.source_sections).get('CHARACTER STAGING', ())
    current = None
    for number, text in staging:
        header = re.fullmatch(r'(?P<name>.+):', text.strip())
        if header and not text.strip().startswith('Relative to'):
            entity = next((item for item in entities
                           if item.name == header['name'] and item.kind == 'character'), None)
            if entity is not None:
                current = entity.source_id
                continue
        station = re.match(
            r'^Station: long side of (?P<parent>.+?) toward (?P<side>\w+); '
            r'(?P<fraction>[\d.]+)% from the (?P<from>\w+) end; '
            r'(?P<end_distance>[\d.]+) m from the (?P<end>\w+) end; '
            r'base point to the long edge (?P<edge>[\d.]+) m', text.strip())
        if station and current:
            station_details.append((current, station['end'],
                                    Decimal(station['end_distance']),
                                    Decimal(station['edge'])))
            continue
        group = re.match(r'^On the long side of .+?: (?P<names>.+?); '
                         r'adjacent centres (?P<gap>[\d.]+) m apart', text.strip())
        if group:
            identities = []
            for name in group['names'].split(', '):
                entity = _resolve(name, entities)
                if entity is not None:
                    identities.append(entity.source_id)
            if identities:
                row_gaps.append((tuple(identities), Decimal(group['gap'])))
            continue
        match = re.match(r'^The (?P<wall>.+?) lies (?:to their anatomical (?P<side>left|right)'
                         r'|(?P<behind>behind) them|(?P<ahead>ahead of) them), '
                         r'(?P<distance>[\d.]+) m from their centre\.$', text.strip())
        if match and current:
            wall = _resolve(match['wall'], entities)
            if wall is not None:
                direction = match['side'] if match['side'] else 'behind' if match['behind'] else 'ahead'
                wall_distance.append((current, wall.source_id, direction,
                                      Decimal(match['distance'])))
    passes = []
    for fact in facts.facts:
        if fact.relation.startswith('ORDER_'):
            passes.append(fact.id)
    world_fact_ids = tuple(fact.id for fact in facts.facts
                           if fact.relation in ('ABOVE_BOUNDS', 'INSIDE_BOUNDS', 'NEAR_WALL',
                                                'LONG_AXIS', 'PARALLEL', 'PERPENDICULAR',
                                                'WALL_GAP') or fact.relation.startswith('ORDER_'))
    return ScenePlan(anchor, tuple(order), order_direction, axes.get(anchor),
                     tuple(above.get(anchor, ())),
                     tuple((child, parent) for parent, children in inside.items() for child in children),
                     tuple(sorted(parent_of.items())),
                     tuple((wall, tuple(children)) for wall, children in sorted(wall_children.items())),
                     tuple(ordered_geometry), stations, wall_relations, tuple(nearest),
                     tuple(wall_distance), tuple(station_details), tuple(row_gaps), tuple(links),
                     tuple(instruments), world_fact_ids,
                     tuple(sorted(entity.source_id for entity in entities if entity.kind == 'wall')),
                     tuple(passes))


def plan_composition(facts: TakeFacts) -> CompositionPlan:
    scene = _parse_scene(facts)
    shots = []
    for shot in facts.shots:
        characters = []
        objects = []
        by_line = dict(shot.lines)
        for fact in facts.facts:
            if fact.shot_id != shot.id:
                continue
            if fact.relation == 'CHARACTER_BOUNDS':
                characters.append(_parse_character(fact, by_line.get(fact.evidence_lines[0], ''), facts.entities))
            elif fact.relation == 'OBJECT_SCREEN_BOUNDS':
                objects.append(_parse_object(fact, by_line.get(fact.evidence_lines[0], ''), facts.entities))
        characters.sort(key=lambda view: (view.x0, view.entity_id))
        objects.sort(key=lambda view: (view.x0, -view.x1, view.entity_id))
        scale = []
        for number, text in shot.lines:
            match = _SCALE.match(text)
            if not match:
                continue
            entity = _resolve(match['name'], facts.entities)
            if entity is not None:
                scale.append(ScaleChange(entity.source_id, _decimal(match['from']),
                                         _decimal(match['to']), number))
        changes = []
        for fact in facts.facts:
            if fact.relation != 'VISIBILITY_CHANGE' or fact.shot_id != shot.id:
                continue
            changes.append(VisibilityChange(fact.start_s, fact.subjects[0], fact.value, None,
                                            fact.evidence_lines[0]))
        openings = _parse_openings(shot, facts.entities)
        shots.append(ShotView(shot.id, shot.start_s, shot.end_s, _parse_camera(shot, facts.entities),
                              tuple(characters), tuple(objects),
                              _parse_zones(shot, facts.entities),
                              _parse_axis(shot, facts.entities),
                              openings[0] if openings else None,
                              _parse_offscreen(facts, shot.id, facts.entities),
                              tuple(scale), tuple(changes), shot.lines))
    return CompositionPlan(scene, tuple(shots),
                           tuple((entity.source_id, entity.name) for entity in facts.entities),
                           facts.limitations)
