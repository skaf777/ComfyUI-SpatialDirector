"""Realize the spatial plan, either as the strict fact preview or as groups.

`realize_spatial` keeps the fail-closed fact preview.  `compose_shot`,
`compose_world` and `compose_staging` write the experimental prose from
composition groups; they only choose words for numbers the plan resolved.
"""
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
import re
from .ir import CompileError
from .ir import Visibility
from .plan import SpatialPlan


@dataclass(frozen=True)
class Clause:
    text: str
    fact_ids: tuple[str, ...]
    scope: str


@dataclass(frozen=True)
class SpatialBlocks:
    clauses: tuple[Clause, ...]
    labels: tuple[tuple[str, str], ...]
    spatial_sha256: str
    limitations: tuple[str, ...]

    @property
    def text(self):
        return '\n'.join(clause.text for clause in self.clauses)


def _join(items):
    if len(items) < 3:
        return ' and '.join(items)
    return ', '.join(items[:-1]) + ', and ' + items[-1]


def realize_stations(plan: SpatialPlan, labels: dict[str, str]) -> tuple[Clause, ...]:
    adjectives = {'NORTH': 'northern', 'SOUTH': 'southern', 'EAST': 'eastern', 'WEST': 'western'}
    ends = {'EAST_WEST': ('western', 'eastern'), 'WEST_EAST': ('eastern', 'western'),
            'NORTH_SOUTH': ('southern', 'northern'), 'SOUTH_NORTH': ('northern', 'southern')}
    clauses = []
    for group in plan.stations:
        if group.side not in adjectives:
            raise CompileError('unsupported station side')
        try:
            names = [labels[member.entity_id] for member in group.members]
            parent = labels[group.parent_id]
        except KeyError as exc:
            raise CompileError(f'missing label for {exc.args[0]}') from exc
        verb = 'stand' if len(names) != 1 else 'stands'
        text = f'{_join(names)} {verb} along the {adjectives[group.side]} long edge of {parent}.'
        # Fractions measure from the negative end of the declared axis.
        if group.axis in ends:
            low, high = ends[group.axis]
            for member in group.members:
                if member.fraction is not None and (member.fraction <= 0.25 or member.fraction >= 0.75):
                    end = low if member.fraction <= 0.25 else high
                    text += f' {labels[member.entity_id]} is near its {end} end.'
        for first, second in group.mutual_pairs:
            text += f' {labels[first]} and {labels[second]} face each other along the long axis.'
        for member in group.members:
            if member.body_direction:
                text += f" {labels[member.entity_id]}'s torso faces {member.body_direction.lower()}."
        clauses.append(Clause(text, group.fact_ids, 'staging'))
    return tuple(clauses)


def realize_world_groups(plan: SpatialPlan, labels: dict[str, str]) -> tuple[Clause, ...]:
    axis_names = {'EAST_WEST': 'east–west', 'WEST_EAST': 'west–east',
                  'NORTH_SOUTH': 'north–south', 'SOUTH_NORTH': 'south–north'}
    directions = {'ORDER_WEST_TO_EAST': ('west', 'east'),
                  'ORDER_EAST_TO_WEST': ('east', 'west'),
                  'ORDER_NORTH_TO_SOUTH': ('north', 'south'),
                  'ORDER_SOUTH_TO_NORTH': ('south', 'north')}
    clauses = []
    for group in plan.world_groups:
        try:
            parent = labels[group.parent_id]
            above = [labels[item] for item in group.above]
            inside = [labels[item] for item in group.inside]
            ordered = [labels[item] for item in group.order]
        except KeyError as exc:
            raise CompileError(f'missing label for {exc.args[0]}') from exc
        sentences = []
        if group.axis in axis_names:
            sentences.append(f"{parent}'s long axis runs {axis_names[group.axis]}.")
        if group.order_direction in directions:
            start, end = directions[group.order_direction]
            sentences.append(f'Along {parent}, from {start} to {end}, are {_join(ordered)}.')
        if above:
            verb = 'is' if len(above) == 1 else 'are'
            sentences.append(f'{_join(above)} {verb} positioned above {parent}.')
        if inside:
            verb = 'lies' if len(inside) == 1 else 'lie'
            sentences.append(f'{_join(inside)} {verb} within the space outlined by {parent}.')
        if sentences:
            clauses.append(Clause(' '.join(sentences), group.fact_ids, 'world'))
    return tuple(clauses)


def realize_spatial(plan: SpatialPlan, labels: dict[str, str], pictures=None) -> SpatialBlocks:
    pictures = pictures or {}
    clauses = list(realize_world_groups(plan, labels))
    for wall in plan.wall_relations:
        try:
            first, second = labels[wall.first], labels[wall.second]
        except KeyError as exc:
            raise CompileError(f'missing label for {exc.args[0]}') from exc
        statements = []
        if wall.parallel:
            statements.append(f'{first} and {second} run parallel within 10 degrees')
        if wall.perpendicular:
            statements.append(f'the directions of {first} and {second} are within 10 degrees of perpendicular')
        if wall.gap_m is not None:
            statements.append(f'their nearest outlines are {wall.gap_m} m apart when seen from above')
        clauses.append(Clause('; '.join(statements) + '.', wall.fact_ids, 'world'))
    clauses.extend(realize_stations(plan, labels))
    for shot in plan.casts:
        if not shot.members:
            continue
        for member in shot.members:
            try:
                name = labels[member.entity_id]
            except KeyError as exc:
                raise CompileError(f'missing label for {member.entity_id}') from exc
            values = [('<' if bound == 'lt' else '') + str(value) for bound, value in member.bounds]
            picture = f' (<Picture {member.picture}>)' if member.picture is not None else ''
            text = (f'At {shot.start_s} s, {name}{picture} occupies {values[0]}–{values[1]}% '
                    f'of frame width and {values[2]}–{values[3]}% of frame height; '
                    f'the apparent height is {values[4]}% of the frame.')
            clauses.append(Clause(text, (member.fact_id,), shot.shot_id))
    original_names = {name: labels[entity_id] for entity_id, name in plan.entity_names}
    name_pattern = re.compile('|'.join(re.escape(name) for name in sorted(original_names, key=len, reverse=True)))
    def translate(text):
        return name_pattern.sub(lambda match: original_names[match.group()], text)

    axes = {(axis.shot_id, axis.anchor_id): axis for axis in plan.projected_axes}
    used_axes = set()
    for group in plan.objects:
        entries = []
        ids = []
        anchor = labels[group.anchor_id]
        related = len(group.members) > 1 or group.members[0].subjects[0] != group.anchor_id
        if related:
            entries.append(f'The equipment associated with {anchor} is arranged as follows.')
        for fact, source in zip(group.members, group.source_lines):
            try:
                name = labels[fact.subjects[0]]
            except KeyError as exc:
                raise CompileError(f'missing label for {exc.args[0]}') from exc
            status, bounds, depth = fact.value
            values = [('<' if operator == 'lt' else '') + str(value) for operator, value in bounds]
            picture = pictures.get(fact.subjects[0])
            ref = f' from <Picture {picture}>' if picture is not None else ''
            if status == Visibility.VISIBLE_RASTER:
                detail = (f'The visible part of {name}{ref} extends from {values[0]}% to {values[1]}% '
                          f'of frame width and from {values[2]}% to {values[3]}% of frame height')
            elif status == Visibility.VISIBLE_PROXY:
                detail = (f'The possible position of {name}{ref} spans {values[0]}%–{values[1]}% '
                          f'across the image and {values[2]}%–{values[3]}% down')
            else:
                raise CompileError('unsupported screen-object evidence')
            if depth:
                measurement, depth_values = depth
                numbers = [('<' if operator == 'lt' else '') + str(value) for operator, value in depth_values]
                qualifier = 'visible surface' if measurement == 'visible surface camera-space depth' else 'centre'
                detail += f"; its {qualifier} is {'–'.join(numbers)} m deep along the viewing direction"
            crop = re.search(r'continues beyond the (.+?) edge(?:s)?(?:;|\.)', source)
            if crop:
                detail += f'; {"its possible position" if group.members and fact.value[0] == Visibility.VISIBLE_PROXY else "it"} continues beyond the {crop[1]} edge'
            hidden = re.search(r'partly hidden by (.+?)(?:;|\.$)', source)
            if hidden:
                detail += f'; it {"may be" if fact.value[0] == Visibility.VISIBLE_PROXY else "is"} partly hidden by {translate(hidden[1])}'
            fraction = re.search(r'(<?[\d.]+%) of projected area visible', source)
            if fraction:
                detail += f'; about {fraction[1]} of its projected image {"may be" if fact.value[0] == Visibility.VISIBLE_PROXY else "is"} visible'
            entries.append(detail + '.')
            ids.append(fact.id)
        axis = axes.get((group.shot_id, group.anchor_id))
        if axis:
            entries.append(_axis_text(axis, anchor))
            ids.append(f'L{axis.evidence_line}')
            used_axes.add((axis.shot_id, axis.anchor_id))
        clauses.append(Clause(' '.join(entries), tuple(ids), group.shot_id))
    for key, axis in axes.items():
        if key not in used_axes:
            clauses.append(Clause(_axis_text(axis, labels[axis.anchor_id]), (f'L{axis.evidence_line}',), axis.shot_id))
    clauses = tuple(clauses)
    ordered_labels = tuple(sorted(labels.items()))
    payload = {'labels': ordered_labels,
               'clauses': [(c.scope, c.text, c.fact_ids) for c in clauses]}
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                         separators=(',', ':')).encode('utf-8')
    return SpatialBlocks(clauses, ordered_labels, hashlib.sha256(encoded).hexdigest(), plan.limitations)


def _axis_text(axis, name):
    if axis.kind == 'outside':
        return f'The projected long axis of {name} lies outside the image.'
    x1, y1 = axis.start_xy
    x2, y2 = axis.end_xy
    if axis.kind == 'inside':
        return (f'The projected long axis of {name} would run from the nearer point at '
                f'{x1}% across and {y1}% down toward screen-{axis.direction}, to the farther point at '
                f'{x2}% across and {y2}% down.')
    return (f'The projected long axis of {name} would enter at {x1}% across and {y1}% down, run toward '
            f'screen-{axis.direction}, and reach its farther end at {x2}% across and {y2}% down; '
            f'its nearer end lies outside the image.')


# ---------------------------------------------------------------------------
# Compositional realization.
#
# Each paragraph is built from one group of related entities: a camera setup,
# a row of people sharing one long side, the equipment carried by one anchor,
# or the architecture behind it.  Numbers come from the plan; this module only
# chooses words.  Nothing here re-measures the scene.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Context:
    labels: dict
    pictures: dict
    subjects: dict
    colors: dict
    pronouns: dict
    scene_type: str = 'INTERIOR'


def _height_reference(context):
    return ('in world coordinates (Y)' if context.scene_type == 'SPACE' else
            'relative to surface Y=0' if context.scene_type == 'SURFACE' else 'above the floor')


@dataclass(frozen=True)
class ShotProse:
    camera: tuple[Clause, ...]
    cast: tuple[Clause, ...]
    environment: tuple[Clause, ...]


_AXIS_NAMES = {'EAST_WEST': 'east–west', 'WEST_EAST': 'west–east',
               'NORTH_SOUTH': 'north–south', 'SOUTH_NORTH': 'south–north'}
_ORDER_NAMES = {'ORDER_WEST_TO_EAST': 'west to east', 'ORDER_EAST_TO_WEST': 'east to west',
                'ORDER_NORTH_TO_SOUTH': 'north to south', 'ORDER_SOUTH_TO_NORTH': 'south to north'}
_SIDE_NAMES = {'north': 'northern', 'south': 'southern', 'east': 'eastern', 'west': 'western'}
_ANGLE_NAMES = {'frontal': 'frontally', 'front three-quarter': 'in a front three-quarter view',
                'profile': 'in profile', 'rear three-quarter': 'in a rear three-quarter view',
                'rear': 'squarely from behind'}


def _lower(text):
    return text[:1].lower() + text[1:] if text else text


def _the(text):
    return 'the ' + _lower(text)


def _none(text):
    return text[:1].upper() + text[1:] if text else text


def _join(items):
    items = list(items)
    if not items:
        return ''
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return items[0] + ' and ' + items[1]
    return ', '.join(items[:-1]) + ' and ' + items[-1]


def _poss(pronoun):
    return {'she': 'her', 'he': 'his', 'they': 'their'}.get(pronoun, 'their')


def _subject(pronoun):
    return {'she': 'she', 'he': 'he', 'they': 'they'}.get(pronoun, 'they')


def _object(pronoun):
    return {'she': 'her', 'he': 'him', 'they': 'them'}.get(pronoun, 'them')


def _metres(value):
    return f'{value} m'


def _range_text(first, second, first_lt=False, second_lt=False):
    left = f'under {first}%' if first_lt else f'{first}%'
    right = f'under {second}%' if second_lt else f'{second}%'
    if first == second and not (first_lt or second_lt):
        return left
    return f'{left}–{right}'


def _side_phrase(x0, x1):
    if x1 <= 20:
        return 'at the far left'
    if x0 >= 80:
        return 'at the far right'
    if x0 <= 22:
        return 'on the left'
    if x1 >= 78:
        return 'on the right'
    if x0 < 45 and x1 > 55:
        return 'across the centre'
    if x1 <= 50:
        return 'left of centre'
    if x0 >= 50:
        return 'right of centre'
    return 'near the centre'


def _picture_ref(context, entity_id):
    picture = context.pictures.get(entity_id)
    return f' from <Picture {picture}>' if picture is not None else ''


def _wall_sides(scene):
    """World side of every wall, derived from its long axis and its centre.

    The wall normal is never used as a name.  A wall whose long axis runs
    east-west is a northern or southern wall; a wall whose long axis runs
    north-south is an eastern or western wall.  The scene anchor (or the mean
    wall centre) supplies the reference coordinate.
    """
    geometry = {item.entity_id: item for item in scene.geometry}
    anchor = geometry.get(scene.anchor_id) if scene.anchor_id else None
    reference = anchor.centre if anchor is not None and anchor.centre is not None else None
    if reference is None:
        centres = [item.centre for item in scene.geometry if item.centre is not None]
        if centres:
            reference = (sum(centre[0] for centre in centres) / len(centres),
                         sum(centre[1] for centre in centres) / len(centres))
    reference = reference or (Decimal('0'), Decimal('0'))
    sides = {}
    for identity in scene.walls:
        item = geometry.get(identity)
        if item is None or item.centre is None:
            continue
        axis = (item.long_axis or '').replace('–', '-').lower()
        x, z = item.centre
        if axis in ('east-west', 'west-east'):
            sides[identity] = 'north' if z < reference[1] else 'south'
        elif axis in ('north-south', 'south-north'):
            sides[identity] = 'east' if x > reference[0] else 'west'
        elif item.width_m is not None and item.depth_m is not None:
            if item.width_m >= item.depth_m:
                sides[identity] = 'north' if z < reference[1] else 'south'
            else:
                sides[identity] = 'east' if x > reference[0] else 'west'
    return sides


def _wall_name(scene, context, identity, sides=None):
    """Readable wall identity: curated wall name, else derived world side."""
    label = context.labels.get(identity, identity)
    if 'wall' in label.lower() or 'partition' in label.lower():
        return label
    sides = sides if sides is not None else _wall_sides(scene)
    side = sides.get(identity)
    if side is None:
        return label
    same_side = [other for other, value in sides.items() if value == side]
    name = f'{_SIDE_NAMES.get(side, side)} wall'
    return name if len(same_side) <= 1 else f'{name} ({label})'


def _subject_ref(context, entity_id):
    label = context.labels.get(entity_id, entity_id)
    number = context.subjects.get(entity_id)
    picture = context.pictures.get(entity_id)
    pieces = []
    if number is not None:
        pieces.append(f'<Subject {number}>')
    if picture is not None:
        pieces.append(f'<Picture {picture}>')
    color = context.colors.get(picture) if picture is not None else None
    if color:
        pieces.append(f'{color} mannequin')
    if not pieces:
        return label
    return f'{label} ({", ".join(pieces)})'


def _view_phrase(view, pronoun):
    side = view.side
    angle = view.angle
    base = None
    if side == 'front':
        base = 'from the front'
    elif side == 'rear':
        base = 'from behind'
    elif side == 'anatomical left':
        base = f'from {_poss(pronoun)} left'
    elif side == 'anatomical right':
        base = f'from {_poss(pronoun)} right'
    if base and angle == 'frontal' and side == 'front':
        return 'frontally'
    if base and angle == 'rear' and side == 'rear':
        return 'squarely from behind'
    if base and angle in _ANGLE_NAMES:
        return f'{base} {_ANGLE_NAMES[angle]}'
    return base or _ANGLE_NAMES.get(angle or '', 'in the frame')


def _screen_phrase(view, pronoun):
    direction = view.screen_direction or ''
    if direction.startswith('toward '):
        return direction
    if direction == 'away from the camera':
        return direction
    if direction == 'the camera':
        return 'toward the camera'
    if direction.startswith('screen-'):
        return f'toward {direction}'
    return None


def _vertical_phrase(view, pronoun):
    if view.y0 <= 1:
        head = 'head at the top edge of the frame'
    else:
        head = f'head near {view.y0}% of frame height'
    if view.y1 >= 99:
        body = 'body running through the bottom edge'
    elif 'bottom' in view.continues:
        body = 'body running off the bottom edge'
    else:
        body = f'body ending at {view.y1}% of frame height'
    return f'{head} and {body}'


def _occluders(context, view, scene):
    names = []
    character_ids = set(context.subjects)
    for identity in view.occluder_ids:
        label = context.labels.get(identity)
        if label is None:
            continue
        if identity in character_ids:
            names.append(label)
        elif 'workstation' in label.lower():
            names.append('the worktop')
        else:
            names.append(_the(label))
    return names


def _occlusion_phrase(context, view, scene, label=None, pronoun_subject=False):
    pronoun = context.pronouns.get(view.entity_id, 'they')
    name = label or context.labels.get(view.entity_id, 'the figure')
    subject = _subject(pronoun) if pronoun_subject else name
    parts = []
    names = _occluders(context, view, scene)
    if names:
        parts.append(f'{subject} is partly hidden by {_join(names)}')
    elif view.hidden_parts:
        parts.append(f'{subject} is partly out of frame')
    if view.visible_fraction is not None and view.visible_fraction < 100:
        parts.append(f'about {view.visible_fraction}% of {_poss(pronoun)} figure stays exposed')
    if not parts:
        return ''
    return ', '.join(parts)


def _end_name(fraction, axis):
    ends = {'EAST_WEST': ('western', 'eastern'), 'WEST_EAST': ('eastern', 'western'),
            'NORTH_SOUTH': ('southern', 'northern'), 'SOUTH_NORTH': ('northern', 'southern')}
    if fraction is None or axis not in ends:
        return None
    low, high = ends[axis]
    return low if fraction <= Decimal('0.5') else high


def _station_phrase(group, member, context):
    """Physical station independent of the character's screen position."""
    if group is None or member is None:
        return ''
    side = _SIDE_NAMES.get((group.side or '').lower(), (group.side or '').lower())
    parent_label = context.labels.get(group.parent_id, 'worktop')
    parent = 'worktop' if 'workstation' in parent_label.lower() else _lower(parent_label)
    end = _end_name(member.fraction, group.axis)
    if end:
        return f'at the {end} end of the {parent}\'s {side} side'
    return f'on the {parent}\'s {side} side'


def _station_groups(composition):
    groups = {}
    for group in composition.scene.stations:
        for member in group.members:
            groups[member.entity_id] = (group, member)
    return groups


def _row_paragraph(views, group, context, scene, near_view, planes):
    member_map = {member.entity_id: member for member in group.members} if group else {}
    parent = context.labels.get(group.parent_id, 'the room') if group else None
    clauses = []
    pronoun_of = lambda view: context.pronouns.get(view.entity_id, 'they')

    if len(views) == 1:
        view = views[0]
        pronoun = pronoun_of(view)
        member = member_map.get(view.entity_id)
        end = _end_name(member.fraction, group.axis) if member and group else None
        side_name = _SIDE_NAMES.get((group.side or '').lower(), (group.side or '').lower()) if group else ''
        if group and parent:
            station = f'keeps the {end} end of the {side_name} long edge of {_the(parent)}'
            if end is None:
                station = f'keeps {_poss(pronoun)} station on the {side_name} long edge of {_the(parent)}'
        else:
            station = 'stands in the frame'
        depth = f', {_metres(view.centre_depth)} from the camera' if view.centre_depth is not None else ''
        clauses.append(Clause(f'{_subject_ref(context, view.entity_id)} {station}{depth}.',
                              (view.fact_id,), f'staging {view.entity_id}'))
        span = _range_text(view.x0, view.x1, *view.bounds_lt[:2])
        plane = planes.get(view.entity_id)
        plane_text = f', {plane},' if plane else ''
        clause = (f'{context.labels.get(view.entity_id)}{plane_text} occupies {span} of frame width, '
                  f'{_vertical_phrase(view, pronoun)}, reading {view.height}% of frame height.')
        occlusion = _occlusion_phrase(context, view, scene)
        if occlusion:
            clause += f' {occlusion[0].upper()}{occlusion[1:]}.'
        clauses.append(Clause(clause, (view.fact_id,), f'staging {view.entity_id}'))
        view_text = _view_phrase(view, pronoun)
        clauses.append(Clause(f'The camera sees {_object(pronoun)} {view_text}.',
                              (view.fact_id,), f'staging {view.entity_id}'))
        direction = _screen_phrase(view, pronoun)
        if direction:
            clauses.append(Clause(f'{_none(_poss(pronoun))} body angles {direction}.',
                                  (view.fact_id,), f'staging {view.entity_id}'))
        return clauses

    first, second = views[0], views[1]
    p_first = pronoun_of(first)
    p_second = pronoun_of(second)
    member_first = member_map.get(first.entity_id)
    member_second = member_map.get(second.entity_id)
    end_first = _end_name(member_first.fraction, group.axis) if member_first and group else None
    end_second = _end_name(member_second.fraction, group.axis) if member_second and group else None
    side = _SIDE_NAMES.get((group.side or '').lower(), (group.side or '').lower()) if group else None
    if group and parent:
        stations = []
        for view, member, end in ((first, member_first, end_first), (second, member_second, end_second)):
            piece = _subject_ref(context, view.entity_id)
            if end:
                piece += f' at the {end} end'
            stations.append(piece)
        distances = [f'{_metres(view.centre_depth)}' if view.centre_depth is not None else None
                     for view in views]
        distance_text = [item for item in distances if item]
        tail = f', {_join(distance_text)} from the camera' if distance_text else ''
        clauses.append(Clause(
            f'{stations[0]} and {stations[1]} keep their stations on the {side} long edge of '
            f'{_the(parent)}{tail}.', tuple(view.fact_id for view in views), 'staging'))

    names = [context.labels.get(view.entity_id) for view in views]
    spans = [_range_text(view.x0, view.x1, *view.bounds_lt[:2]) for view in views]
    for index, view in enumerate(views):
        pronoun = pronoun_of(view)
        plane = planes.get(view.entity_id)
        plane_text = f', {plane},' if plane else ''
        if view.x1 - view.x0 <= Decimal('2') or (
                view.x1 - view.x0 <= Decimal('12') and (view.x0 <= 2 or view.x1 >= 98)):
            text = (f'Only a narrow fragment of {names[index]} shows '
                    f'{_side_phrase(view.x0, view.x1)}, {spans[index]} of frame width')
        else:
            text = (f'{names[index]}{plane_text} occupies {spans[index]} of frame width, '
                    f'{_vertical_phrase(view, pronoun)}, reading {view.height}% of frame height')
        occlusion = _occlusion_phrase(context, view, scene, label=names[index],
                                      pronoun_subject=True)
        if occlusion:
            text += f'; {occlusion}'
        clauses.append(Clause(text + '.', (view.fact_id,), 'staging'))

    views_text = [f'{context.labels.get(view.entity_id)} {_view_phrase(view, pronoun_of(view))}'
                  for view in views]
    if views_text[0].split(' ', 1)[1] == views_text[1].split(' ', 1)[1]:
        clauses.append(Clause(f'The camera sees both {views_text[0].split(" ", 1)[1]}.',
                              tuple(view.fact_id for view in views), 'staging'))
    else:
        clauses.append(Clause(f'The camera sees {views_text[0]} and {views_text[1]}.',
                              tuple(view.fact_id for view in views), 'staging'))
    directions = []
    for view in views:
        direction = _screen_phrase(view, pronoun_of(view))
        if direction:
            directions.append((context.labels.get(view.entity_id), direction))
    if len(directions) == 2 and directions[0][1] == directions[1][1]:
        clauses.append(Clause(f'Both bodies angle {directions[0][1]}.',
                              tuple(view.fact_id for view in views), 'staging'))
    elif directions:
        clauses.append(Clause(_join([f'{name}\'s body angles {direction}'
                                     for name, direction in directions]) + '.',
                              tuple(view.fact_id for view in views), 'staging'))

    if near_view is not None and max(view.height for view in views) < near_view.height * Decimal('0.7'):
        clauses.append(Clause(
            f'At {views[0].height}% and {views[1].height}% of frame height they read well below '
            f'{context.labels.get(near_view.entity_id, "the nearest figure")} at '
            f'{near_view.height}% of frame height.',
            tuple(view.fact_id for view in views), 'scale'))
    return clauses


def _placement_text(placement):
    if not placement:
        return None
    match = re.match(r'(toward the \w+ end|near its \w+ end|near its middle)', placement)
    return match[1] if match else None


def _wall_order(wall_id, children, geometry, labels):
    wall = geometry.get(wall_id)
    axis = wall.long_axis if wall is not None else None
    axis_index = 0 if axis in ('east–west', 'west–east') else 1

    def key(identity):
        item = geometry.get(identity)
        if item is not None and item.centre is not None:
            return (0, item.centre[axis_index], labels.get(identity, identity))
        return (1, Decimal('0'), labels.get(identity, identity))
    return sorted(children, key=key)


def _compose_world(composition, context):
    scene = composition.scene
    clauses = []
    geometry = {item.entity_id: item for item in scene.geometry}
    anchor = scene.anchor_id
    anchor_label = context.labels.get(anchor, 'workstation') if anchor else None
    if anchor and anchor in geometry:
        item = geometry[anchor]
        if scene.axis in ('EAST_WEST', 'WEST_EAST'):
            text = f'{_none(_the(anchor_label))} measures {item.width_m} m east–west by {item.depth_m} m north–south'
        elif scene.axis in ('NORTH_SOUTH', 'SOUTH_NORTH'):
            text = f'{_none(_the(anchor_label))} measures {item.depth_m} m north–south by {item.width_m} m east–west'
        else:
            text = f'{_none(_the(anchor_label))} measures {item.width_m} m by {item.depth_m} m'
        top = item.top_m if item.top_m is not None else item.height_m
        if top is not None:
            text += f', its top {top} m {_height_reference(context)}'
        if scene.axis in _AXIS_NAMES:
            text += f', its long axis running {_AXIS_NAMES[scene.axis]}'
        clauses.append(Clause(text + '.', scene.world_fact_ids, 'world'))
    inside = {}
    for child, parent in scene.inside:
        inside.setdefault(parent, []).append(child)
    if scene.order:
        items = []
        for identity in scene.order:
            label = context.labels.get(identity)
            if label is None:
                continue
            piece = _the(label)
            children = [child for child in inside.get(identity, ()) if child in context.labels]
            if children:
                piece += f' holding {_join(_the(context.labels[child]) for child in children)}'
            items.append(piece)
        direction = _ORDER_NAMES.get(scene.order_direction or '', 'one end to the other')
        clauses.append(Clause(f'From {direction} along its top are {_join(items)}.',
                              scene.world_fact_ids, 'world'))
        if scene.links:
            chain = (len(scene.links) >= 2 and
                     all(scene.links[index][1] == scene.links[index + 1][0]
                         for index in range(len(scene.links) - 1)))
            if chain:
                labels = [context.labels.get(scene.links[0][0])]
                labels += [context.labels.get(link[1]) for link in scene.links]
                gaps = [str(link[2]) for link in scene.links]
                if all(label is not None for label in labels):
                    clauses.append(Clause(
                        f'Along the top, {_join(_the(label) for label in labels)} stand in sequence, '
                        f'{_join(gaps)} m apart centre to centre.', scene.world_fact_ids, 'world'))
            else:
                pieces = []
                for first, second, gap in scene.links:
                    first_label = context.labels.get(first)
                    second_label = context.labels.get(second)
                    if first_label and second_label:
                        pieces.append(f'{_the(first_label)} is {gap} m from {_the(second_label)}')
                if pieces:
                    clauses.append(Clause(f'Centre to centre, {_join(pieces)}.',
                                          scene.world_fact_ids, 'world'))
    if anchor and scene.axis in _AXIS_NAMES and anchor in geometry:
        own_axis = _AXIS_NAMES[scene.axis]
        parallel_walls = []
        for wall in scene.walls:
            item = geometry.get(wall)
            if item is None or item.long_axis is None:
                continue
            axes = set(item.long_axis.replace('–', '-').split('-'))
            own = set(own_axis.replace('–', '-').split('-'))
            if axes == own and wall in context.pictures:
                parallel_walls.append(wall)
        if parallel_walls:
            clauses.append(Clause(
                f'The workstation\'s long axis runs parallel to '
                f'{_join(_the(context.labels.get(wall, wall)) for wall in parallel_walls)}.',
                scene.world_fact_ids, 'world'))
    attached = {child for children in inside.values() for child in children}
    for wall, children in scene.wall_children:
        label = context.labels.get(wall)
        if label is None or not children:
            continue
        direct = [child for child in children if child not in attached]
        pieces = []
        for child in _wall_order(wall, direct, geometry, context.labels):
            child_label = context.labels.get(child)
            if child_label is None:
                continue
            piece = _the(child_label)
            placement = _placement_text(geometry[child].placement if child in geometry else None)
            if placement:
                piece += f' {placement}'
            nested = [item for item in inside.get(child, ()) if item in context.labels]
            if nested:
                piece += f', carrying {_join(_the(context.labels[item]) for item in nested)}'
            pieces.append(piece)
        if pieces:
            clauses.append(Clause(f'{_none(_the(label))}{_picture_ref(context, wall)} carries {_join(pieces)}.',
                                  scene.world_fact_ids, 'world'))
    passage = next((entity for entity in context.labels
                    if context.pictures.get(entity) is not None
                    and 'passage' in context.labels[entity].lower()), None)
    if passage:
        text = (f'{_none(_the(context.labels[passage]))}{_picture_ref(context, passage)} opens into '
                f'the connected technical room')
        console = None
        for wall, children in scene.wall_children:
            for child in children:
                if 'console' in context.labels.get(child, '').lower():
                    console = (child, wall)
                    break
            if console:
                break
        if console is not None:
            text += (f', where {_the(context.labels[console[0]])} stands against '
                     f'{_the(context.labels.get(console[1], console[1]))}')
        clauses.append(Clause(text + '.', scene.world_fact_ids, 'world'))
    return tuple(clauses)


def _compose_staging(composition, context):
    scene = composition.scene
    stations = {}
    for group in scene.stations:
        for member in group.members:
            stations[member.entity_id] = (group, member)
    clauses = []
    rows = {}
    for group in scene.stations:
        rows.setdefault((group.parent_id, group.side), group)
    ordered = sorted(rows.items(), key=lambda item: (item[0][1], item[0][0]))
    nearest = {(first, second): distance for first, second, distance in scene.nearest}
    gaps = {frozenset(identities): distance for identities, distance in scene.row_gaps}
    for (parent, side), group in ordered:
        members = [member for member in group.members]
        members.sort(key=lambda member: (member.fraction is None,
                                         member.fraction if member.fraction is not None else Decimal(0),
                                         member.entity_id))
        if not members:
            continue
        pieces = []
        for member in members:
            end = _end_name(member.fraction, group.axis)
            label = context.labels.get(member.entity_id, member.entity_id)
            pieces.append(f'{label} near its {end} end' if end else label)
        gap = None
        if len(members) == 2:
            gap = gaps.get(frozenset((members[0].entity_id, members[1].entity_id)))
            if gap is None:
                gap = nearest.get((members[0].entity_id, members[1].entity_id)) or \
                    nearest.get((members[1].entity_id, members[0].entity_id))
        names = [context.labels.get(member.entity_id, member.entity_id) for member in members]
        text = (f'{_join(names)} stand along the '
                f'{_SIDE_NAMES.get((side or "").lower(), (side or "").lower())} long edge of '
                f'{_the(context.labels.get(parent, "the room"))}, {_join(pieces)}')
        if gap is not None:
            text += f', {gap} m apart'
        text += '.'
        directions = []
        for member in members:
            label = context.labels.get(member.entity_id, member.entity_id)
            if member.body_direction:
                directions.append(f'{label}\'s torso faces {member.body_direction.lower()}')
        mutual = bool(group.mutual_pairs)
        if mutual:
            text += ' They face each other along the worktop'
            text += (', ' + ' and '.join(directions) + '.') if directions else '.'
        elif directions:
            same = len({member.body_direction for member in members}) == 1
            if same:
                text += f' Both face the worktop, their torsos turned {members[0].body_direction.lower()}.'
            else:
                text += f' Both face the worktop, {_join(directions)}.'
        clauses.append(Clause(text, group.fact_ids, 'staging'))
        offset_parts = []
        for member in members:
            detail = next((item for item in scene.station_details
                           if item[0] == member.entity_id), None)
            if detail is None:
                continue
            _, end, end_distance, edge = detail
            label = context.labels.get(member.entity_id, member.entity_id)
            offset_parts.append(f'{label} is {end_distance} m from the '
                                f'{_SIDE_NAMES.get(end, end)} end and {edge} m back from the edge')
        if offset_parts:
            clauses.append(Clause('Measured from the table, ' + _join(offset_parts) + '.',
                                  (), 'staging'))
        wall_parts = []
        for member in members:
            facts = [(wall, direction, distance) for character, wall, direction, distance
                     in scene.wall_distance if character == member.entity_id and distance <= Decimal('4')]
            facts.sort(key=lambda item: (item[1] != 'behind', item[2]))
            chosen = facts[:2]
            if not chosen:
                continue
            pronoun = context.pronouns.get(member.entity_id, 'they')
            label = context.labels.get(member.entity_id, member.entity_id)
            pieces = []
            for wall, direction, distance in chosen:
                wall_label = _the(context.labels.get(wall, wall))
                if direction == 'behind':
                    pieces.append(f'{wall_label} {distance} m behind {_object(pronoun)}')
                else:
                    pieces.append(f'{wall_label} {distance} m to {_poss(pronoun)} {direction}')
            wall_parts.append(f'{label} has {_join(pieces)}')
        if wall_parts:
            clauses.append(Clause('; '.join(wall_parts) + '.', (), 'staging'))
    same_pairs = {frozenset(identities) for identities, _ in scene.row_gaps}
    seen = set()
    across = []
    for first, second, distance in scene.nearest:
        pair = frozenset((first, second))
        if pair in seen or pair in same_pairs:
            continue
        seen.add(pair)
        first_label = context.labels.get(first)
        second_label = context.labels.get(second)
        if first_label and second_label:
            across.append(f'{first_label} is {distance} m from {second_label}')
    if across:
        clauses.append(Clause('Across the worktop, ' + _join(across) + ', measured centre to centre.',
                              (), 'staging'))
    opposite = []
    rows_by_side = {side: [member for member in group.members] for (_, side), group in ordered}
    for member in rows_by_side.get('north', ()):
        candidates = [other for other in rows_by_side.get('south', ())
                      if member.fraction is not None and other.fraction is not None
                      and abs(member.fraction - other.fraction) <= Decimal('0.10')]
        for other in candidates:
            opposite.append((context.labels.get(member.entity_id), context.labels.get(other.entity_id)))
    if opposite:
        pieces = [f'{first} stands directly opposite {second}' for first, second in opposite]
        clauses.append(Clause(' and '.join(pieces) + ' across the worktop.', (), 'staging'))
    clauses.append(Clause('These stations and body orientations stay fixed for the whole take.',
                          (), 'staging'))
    return tuple(clauses)


def _visible(shot):
    return {view.entity_id: view for view in shot.objects}


def _opposite(direction):
    if not direction:
        return None
    parts = direction.split('-')
    swapped = []
    for part in parts:
        swapped.append({'north': 'south', 'south': 'north', 'east': 'west', 'west': 'east'}.get(part, part))
    return '-'.join(swapped)


def _shot_size(shot, context):
    heights = [view.height for view in shot.characters]
    if not heights:
        return 'group view'
    height = max(heights)
    single = len(shot.characters) == 1
    if single:
        if height >= 85:
            size = 'close single'
        elif height >= 55:
            size = 'medium close single'
        elif height >= 35:
            size = 'medium single'
        else:
            size = 'wide single'
    else:
        if height >= 90:
            size = 'close group view'
        elif height >= 70:
            size = 'medium group view'
        else:
            size = 'group view'
    camera = shot.camera
    if camera.height_m is not None and Decimal('1.4') <= camera.height_m <= Decimal('1.8'):
        return 'an eye-level ' + size
    if camera.height_m is not None and camera.height_m < Decimal('1.4'):
        return 'a low ' + size
    if camera.height_m is not None and camera.height_m > Decimal('1.8'):
        return 'a high ' + size
    return 'a ' + size


def _time_text(value):
    minutes = int(value // 60)
    return f'{minutes:02d}:{value - Decimal(minutes * 60):06.3f}'


def _camera_clauses(shot, scene, context, index):
    camera = shot.camera
    clauses = []
    label = None
    if camera.subject_id is not None:
        label = context.labels.get(camera.subject_id)
    subject_view = next((view for view in shot.characters
                         if view.entity_id == camera.subject_id), None)
    single = len(shot.characters) == 1 and subject_view is not None
    if index == 0:
        opening = f'[Shot {index + 1}] {_time_text(shot.start_s)}–{_time_text(shot.end_s)}.'
    else:
        opening = f'[Shot {index + 1}] At {_time_text(shot.start_s)}, the camera cuts to'
    if single:
        pronoun = context.pronouns.get(subject_view.entity_id, 'they')
        size = _shot_size(shot, context)
        view_text = _view_phrase(subject_view, pronoun)
        detail = f'{size} of {label} {view_text}'
        if camera.eye_distance is not None:
            detail += f', {camera.eye_distance} m from {_poss(pronoun)} eye'
            if camera.eye_offset is not None:
                detail += f' and {camera.eye_offset} m above eye level'
            if camera.height_m is not None:
                detail += f' at {camera.height_m} m {_height_reference(context)}'
        elif camera.height_m is not None:
            detail += f' at {camera.height_m} m {_height_reference(context)}'
        if camera.anchor_parent is not None:
            parent = _the(context.labels.get(camera.anchor_parent, 'worktop'))
            if camera.anchor_where == 'above' and camera.above_top_m is not None:
                detail += (f', over {parent} footprint and {camera.above_top_m} m '
                           f'above its top surface')
            elif camera.anchor_where == 'corner' and camera.anchor_end and camera.anchor_side:
                detail += f', at the {camera.anchor_side}-{camera.anchor_end} corner of {parent}'
            elif camera.anchor_where == 'end' and camera.anchor_end:
                detail += f', at the {camera.anchor_end} end of {parent}'
        if camera.axis_relation:
            if camera.axis_relation == 'along':
                detail += ", looking along the workstation's long axis"
            elif camera.axis_angle is not None:
                detail += f", {camera.axis_angle}° off the workstation's long axis"
        if index == 0:
            clauses.append(Clause(opening, (), 'camera'))
            clauses.append(Clause(f'{_none(detail)}.', (), 'camera'))
        else:
            clauses.append(Clause(f'{opening} {detail[0].lower()}{detail[1:]}.', (), 'camera'))
    else:
        direction = camera.direction
        from_side = _opposite(direction)
        size = _shot_size(shot, context)
        place = None
        if camera.anchor_parent is not None:
            parent = _the(context.labels.get(camera.anchor_parent, 'worktop'))
            if camera.anchor_where == 'corner' and camera.anchor_end and camera.anchor_side:
                place = f'the {camera.anchor_side}-{camera.anchor_end} corner of {parent}'
            elif camera.anchor_where == 'end' and camera.anchor_end:
                place = f'the {camera.anchor_end} end of {parent}'
            elif camera.anchor_where == 'above':
                place = f'over the {parent} footprint'
            else:
                place = f'the {parent} footprint'
        parts = []
        if place:
            parts.append(place)
        if camera.footprint_m is not None:
            parts.append(f'{camera.footprint_m} m out from its edge')
        if camera.centre_m is not None:
            parts.append(f'{camera.centre_m} m from its centre in plan')
        standing = ''
        if camera.height_m is not None:
            standing = f'{camera.height_m} m {_height_reference(context)}'
        if camera.above_top_m is not None:
            standing = (f'{camera.above_top_m} m above its top surface' +
                        (f' and {camera.height_m} m {_height_reference(context)}' if camera.height_m else ''))
        sentence = 'The camera stands'
        if standing:
            sentence += f' {standing}'
        if parts:
            sentence += f' at {_join(parts)}'
        if direction:
            sentence += f', looking {direction}'
        clauses.append(Clause(sentence + '.', (), 'camera'))
        if from_side:
            backdrop = f'{_none(size)} from the {from_side}.'
            if index == 0:
                clauses.insert(0, Clause(backdrop, (), 'camera'))
                clauses.insert(0, Clause(opening, (), 'camera'))
            else:
                clauses.insert(0, Clause(f'{opening} {backdrop[0].lower()}{backdrop[1:]}', (), 'camera'))

    fov_from, fov_to = camera.fov_from, camera.fov_to
    move = camera.moves[0] if camera.moves else None
    if move and move.fov_from is not None and move.fov_to is not None:
        fov_from, fov_to = move.fov_from, move.fov_to
    axis = None
    if camera.axis_relation and camera.axis_parent is not None:
        if camera.axis_relation == 'along':
            axis = "along the workstation's long axis"
        elif camera.axis_angle is not None:
            axis = f"{camera.axis_angle}° off the workstation's long axis"
        else:
            axis = "diagonally across the workstation's long axis"
    if axis and not single:
        # Fold the axis relation into the last framing sentence instead of a separate clause.
        clauses[-1] = Clause(
            clauses[-1].text.rstrip('.') + f', {axis}.', clauses[-1].fact_ids, clauses[-1].scope)
    if move is not None:
        if move.static:
            if fov_from is not None:
                clauses.append(Clause(f'At a {fov_from}° vertical field of view the camera holds its '
                                      f'position without moving.', (), 'camera'))
            else:
                clauses.append(Clause('The camera holds its position without moving.', (), 'camera'))
        else:
            parts = []
            if move.distance_m is not None and move.toward:
                parts.append(f'moves {move.distance_m} m {move.toward}')
            if move.turn_deg is not None and move.turn_toward:
                parts.append(f'swings {move.turn_deg}° toward the {move.turn_toward}')
            if move.subject_id is not None and context.labels.get(move.subject_id):
                name = context.labels[move.subject_id]
                parts.append(f'closes from {move.subject_from} m to {move.subject_to} m '
                             f'from {name}' if move.subject_from != move.subject_to else
                             f'stays {move.subject_from} m from {name}')
            movement = (parts[0] if len(parts) == 1 else ', '.join(parts[:-1]) + ' and ' + parts[-1])
            if fov_from is not None and fov_to is not None and fov_to != fov_from:
                clauses.append(Clause(
                    f'The vertical field of view narrows from {fov_from}° to {fov_to}° while the '
                    f'camera {movement}.', (), 'camera'))
            elif fov_from is not None:
                clauses.append(Clause(f'At a {fov_from}° vertical field of view the camera {movement}.',
                                      (), 'camera'))
            else:
                clauses.append(Clause(f'Over the shot the camera {movement}.', (), 'camera'))
    elif fov_from is not None:
        if fov_to is not None and fov_to != fov_from:
            clauses.append(Clause(f'The vertical field of view narrows from {fov_from}° to {fov_to}°.',
                                  (), 'camera'))
        else:
            clauses.append(Clause(f'The vertical field of view is {fov_from}°.', (), 'camera'))
    return tuple(clauses)


def _equipment_clauses(shot, scene, context):
    views = _visible(shot)
    anchor = scene.anchor_id
    anchor_view = views.get(anchor) if anchor else None
    clauses = []
    if anchor_view is not None:
        anchor_label = context.labels.get(anchor)
        anchor_text = ('workstation' if anchor_label and 'workstation' in anchor_label.lower()
                       and shot.characters else anchor_label)
        span = _range_text(anchor_view.x0, anchor_view.x1, *anchor_view.bounds_lt[:2])
        axis = shot.axis if shot.axis and shot.axis.entity_id == anchor else None
        text = (f'{_none(_the(anchor_text))}{_picture_ref(context, anchor)} '
                f'fills the lower part of the frame, {span} of frame width')
        if anchor_view.y1 >= 99 or 'bottom' in anchor_view.continues:
            text += ', its near edge running off the bottom'
        if axis is not None:
            text += f'; its projected longitudinal axis {_axis_phrase(axis)}'
        clauses.append(Clause(text + '.', (anchor_view.fact_id,), 'environment'))
    inside = {}
    for child, parent in scene.inside:
        inside[parent] = child
    order = [identity for identity in scene.order if identity in views]
    if not order:
        order = [identity for identity in scene.above if identity in views]
    if order:
        pieces = []
        depths = []
        proxy_flags = []
        for identity in order:
            view = views[identity]
            span = _range_text(view.x0, view.x1, *view.bounds_lt[:2])
            piece = f'{_the(context.labels.get(identity, identity))} ' \
                    f'{"approximately at" if not view.raster else "at"} {span} of frame width'
            child = inside.get(identity)
            if child is not None and child in context.labels:
                piece += f' with {_the(context.labels[child])} inside'
            pieces.append(piece)
            proxy_flags.append(not view.raster)
            if view.depth_from is not None:
                depths.append(view.depth_from)
        if anchor_view is not None and scene.order:
            direction = _ORDER_NAMES.get(scene.order_direction or '', 'one end to the other')
            text = f'Along it, from {direction}, are {_join(pieces)}'
        elif len(order) == 1 and views[order[0]].x1 - views[order[0]].x0 <= Decimal('5'):
            view = views[order[0]]
            label = context.labels.get(order[0], order[0])
            qualifier = 'approximately ' if not view.raster else ''
            text = (f'A sliver of {_the(label)} shows {qualifier}at '
                    f'{_range_text(view.x0, view.x1, *view.bounds_lt[:2])} of frame width')
        elif len(order) == 1:
            view = views[order[0]]
            label = context.labels.get(order[0], order[0])
            qualifier = 'approximately ' if not view.raster else ''
            text = (f'{_none(_the(label))} remains {qualifier}at '
                    f'{_range_text(view.x0, view.x1, *view.bounds_lt[:2])} of frame width')
        else:
            verb = 'remains' if len(order) == 1 else 'remain'
            text = f'Only {_join(pieces)} {verb} in this view'
        if depths and len(set(proxy_flags)) == 1:
            low, high = min(depths), max(depths)
            text += (f', about {low}–{high} m out' if low != high else f', about {low} m out')
        clauses.append(Clause(text + '.', tuple(views[identity].fact_id for identity in order),
                              'environment'))
    occluded = {}
    for identity in order if order else ():
        hidden = tuple(_occluders(context, views[identity], scene))
        if hidden:
            occluded.setdefault(hidden, []).append(_the(context.labels.get(identity, identity)))
    for hidden, labels in occluded.items():
        verb = 'are' if len(labels) > 1 else 'is'
        clauses.append(Clause(f'{_none(_join(labels))} {verb} partly behind {_join(hidden)}.',
                              (), 'environment'))
    return clauses


def s_ending(items):
    return '' if len(items) == 1 else 's'


def _wall_clauses(shot, scene, context):
    views = _visible(shot)
    children = dict(scene.wall_children)
    geometry = {item.entity_id: item for item in scene.geometry}
    beyond = {identity for identity, _, _ in shot.opening.beyond} if shot.opening else set()
    clauses = []
    walls = [view for view in shot.objects
             if view.raster and view.entity_id in scene.walls and view.entity_id not in beyond]
    walls.sort(key=lambda view: (view.x0, view.entity_id))
    for wall in walls:
        wall_label = context.labels.get(wall.entity_id, wall.entity_id)
        span = _range_text(wall.x0, wall.x1, *wall.bounds_lt[:2])
        text = (f'{_none(_the(wall_label))}{_picture_ref(context, wall.entity_id)} closes the '
                f'background {_side_phrase(wall.x0, wall.x1)}, across {span} of frame width')
        if 'left' in wall.continues:
            text += ', running past the left edge'
        if 'right' in wall.continues:
            text += ', running past the right edge'
        pieces = []
        for identity in children.get(wall.entity_id, ()):
            child = views.get(identity)
            if child is None or not child.raster:
                continue
            if child.visible_area is not None and child.visible_area < Decimal('0.4'):
                continue
            label = context.labels.get(identity)
            if label is None:
                continue
            piece = f'{_the(label)} at {_range_text(child.x0, child.x1, *child.bounds_lt[:2])}'
            placement = _placement_text(geometry[identity].placement if identity in geometry else None)
            if placement:
                piece += f' {placement}'
            pieces.append(piece)
        if pieces:
            text += f', with {_join(pieces)} against it'
        clauses.append(Clause(text + '.', (wall.fact_id,) if wall.fact_id else (), 'environment'))
    return clauses


def _opening_clauses(shot, scene, context):
    opening = shot.opening
    if opening is None:
        return ()
    label = context.labels.get(opening.entity_id, 'the opening')
    span = _range_text(opening.x0, opening.x1)
    text = (f'{_none(_the(label))}{_picture_ref(context, opening.entity_id)} opens approximately '
            f'{_side_phrase(opening.x0, opening.x1)}, {span} of frame width')
    if opening.y0 <= 1 and opening.y1 >= 99:
        text += ', at full height'
    if opening.x0 <= 1:
        text += ', and reaches the left edge'
    elif opening.x1 >= 99:
        text += ', and reaches the right edge'
    if opening.beyond:
        pieces = []
        for identity, first, second in opening.beyond[:4]:
            name = context.labels.get(identity)
            if name is None:
                continue
            piece = f'{_the(name)} {first}–{second} m beyond'
            pieces.append(piece)
        if pieces:
            text += f'; through it {_join(pieces)}'
    clauses = [Clause(text + '.', (), 'environment')]
    return tuple(clauses)


def _free_object_clauses(shot, scene, context, handled):
    pieces = []
    for view in shot.objects:
        if not view.raster or view.entity_id in handled:
            continue
        if view.visible_area is not None and view.visible_area < Decimal('0.8'):
            continue
        label = context.labels.get(view.entity_id)
        if label is None:
            continue
        pieces.append(f'{_the(label)} at {_range_text(view.x0, view.x1, *view.bounds_lt[:2])}')
    if not pieces:
        return ()
    verb = 'is' if len(pieces) == 1 else 'are'
    return (Clause(f'Also visible {verb} {_join(pieces)}.', (), 'environment'),)


def _offscreen_clauses(shot, scene, context):
    character_ids = set(context.subjects)
    characters = {}
    objects = {}
    key_ids = set(scene.above)
    key_ids |= {child for child, parent in scene.inside if parent in key_ids}
    passage = next((entity for entity in context.labels
                    if context.pictures.get(entity) is not None
                    and 'passage' in context.labels[entity].lower()), None)
    if passage:
        key_ids.add(passage)

    def phrase_for(detail):
        detail = detail.lower()
        if 'beyond the screen-left edge' in detail:
            return 'beyond the left edge'
        if 'beyond the screen-right edge' in detail:
            return 'beyond the right edge'
        if 'beyond the bottom-right corner' in detail:
            return 'below the bottom-right corner'
        if 'beyond the bottom edge' in detail:
            return 'below the bottom edge'
        if 'behind the camera' in detail:
            return 'behind the camera'
        if 'fully hidden' in detail:
            return 'hidden'
        return 'outside the frame'

    for note in shot.offscreen:
        phrase = phrase_for(note.detail)
        if note.entity_id in character_ids:
            characters.setdefault(phrase, []).append(context.labels.get(note.entity_id, note.entity_id))
        elif note.entity_id in key_ids:
            objects.setdefault(phrase, []).append(_the(context.labels.get(note.entity_id, note.entity_id)))
    clauses = []
    for phrase, names in sorted(characters.items(), key=lambda item: min(item[1])):
        verb = 'stays' if len(names) == 1 else 'stay'
        clauses.append(Clause(f'{_none(_join(names))} {verb} {phrase}.', (), 'environment'))
    for phrase, names in sorted(objects.items(), key=lambda item: min(item[1])):
        names = names[:3]
        singular = len(names) == 1 and not names[0].rstrip('.').endswith('s')
        verb = 'remains' if singular else 'remain'
        clauses.append(Clause(f'{_none(_join(names))} {verb} {phrase}.', (), 'environment'))
    return tuple(clauses)


def _compose_environment(shot, composition, context):
    scene = composition.scene
    clauses = []
    clauses.extend(_equipment_clauses(shot, scene, context))
    clauses.extend(_opening_clauses(shot, scene, context))
    clauses.extend(_wall_clauses(shot, scene, context))
    handled = set()
    if scene.anchor_id:
        handled.add(scene.anchor_id)
        handled.update(scene.above)
        handled.update(child for child, parent in scene.inside)
    for wall, children in scene.wall_children:
        handled.add(wall)
        handled.update(children)
    handled.update(scene.walls)
    for relation in scene.wall_relations:
        handled.update((relation.first, relation.second))
    if shot.opening is not None:
        handled.add(shot.opening.entity_id)
    clauses.extend(_free_object_clauses(shot, scene, context, handled))
    clauses.extend(_offscreen_clauses(shot, scene, context))
    return tuple(clauses)


def _plane_for(view, zones, depths):
    mapping = {'foreground': 'in the foreground', 'midground': 'in the middle distance',
               'background': 'in the background'}
    for zone in ('foreground', 'midground', 'background'):
        if zone in zones.get(view.entity_id, ()):
            return mapping[zone]
    values = [depth for depth in depths if depth is not None]
    if view.centre_depth is None or len(values) < 2:
        return 'in the middle distance'
    low, high = min(values), max(values)
    if high == low:
        return 'in the middle distance'
    if view.centre_depth <= low + (high - low) / 3:
        return 'in the foreground'
    if view.centre_depth >= low + (high - low) * 2 / 3:
        return 'in the background'
    return 'in the middle distance'


def _compose_cast(shot, composition, context):
    scene = composition.scene
    station_of = {}
    for group in scene.stations:
        for member in group.members:
            station_of[member.entity_id] = group
    rows = {}
    for view in shot.characters:
        group = station_of.get(view.entity_id)
        key = (group.parent_id, group.side) if group is not None else (None, None)
        rows.setdefault(key, []).append(view)

    def depth_key(item):
        depths = [view.centre_depth for view in item[1] if view.centre_depth is not None]
        return min(depths) if depths else Decimal('999')

    clauses = []
    words = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six'}
    count = len(shot.characters)
    if count:
        clauses.append(Clause(
            f'Exactly {words.get(count, count)} {"person is" if count == 1 else "people are"} visible.',
            (), 'cast'))
    near_view = None
    row_items = sorted(rows.items(), key=depth_key)
    zones = dict(shot.zones)
    depths = [view.centre_depth for view in shot.characters]
    planes = {view.entity_id: _plane_for(view, zones, depths) for view in shot.characters}
    for index, ((parent, side), views) in enumerate(row_items):
        group = next((item for item in scene.stations
                      if item.parent_id == parent and item.side == side), None) if parent else None
        head = views[:2]
        clauses.extend(_row_paragraph(head, group, context, scene, near_view, planes))
        for extra in views[2:]:
            clauses.extend(_row_paragraph((extra,), group, context, scene, near_view, planes))
        if near_view is None:
            near_view = min((view for view in views if view.centre_depth is not None),
                            key=lambda view: view.centre_depth, default=views[0])
    visible = {view.entity_id for view in shot.characters}
    changes = [change for change in shot.scale_changes if change.entity_id in visible]
    if changes:
        pieces = []
        previous_verb = None
        for index, change in enumerate(changes):
            label = context.labels.get(change.entity_id, change.entity_id)
            verb = 'grows' if change.end_height > change.start_height else 'shrinks'
            if index == 0:
                pieces.append(f'{label} {verb} from {change.start_height}% to '
                              f'{change.end_height}% of frame height')
            elif verb == previous_verb:
                pieces.append(f'{label} from {change.start_height}% to {change.end_height}%')
            else:
                pieces.append(f'{label} {verb} from {change.start_height}% to {change.end_height}%')
            previous_verb = verb
        clauses.append(Clause(_join(pieces) + ' during the shot.', (), 'scale'))
    verbs = {Visibility.OCCLUDED: 'passes fully out of sight',
             Visibility.PERIPHERAL: 'leaves the frame but stays in the peripheral view',
             Visibility.OUTSIDE_VIEW: 'leaves the frame',
             Visibility.BEHIND_CAMERA: 'moves behind the camera',
             Visibility.UNRESOLVED: 'becomes unresolved'}
    for change in shot.visibility_changes:
        if change.entity_id not in visible:
            continue
        phrase = verbs.get(change.status)
        if phrase is None:
            continue
        clauses.append(Clause(
            f'At {_time_text(change.at_s)}, {context.labels.get(change.entity_id)} {phrase}.',
            (), 'visibility'))
    return tuple(clauses)


def compose_shot(shot, composition, context, index, gaze=None):
    return ShotProse(_camera_v2(shot, context, index),
                     _cast_v2(shot, composition, context, gaze or {}),
                     _background_v2(shot, composition, context))


def compose_world(composition, context):
    return _world_v2(composition, context)


def compose_staging(composition, context):
    return _compose_staging_v2(composition, context)


def _compose_staging_v2(composition, context):
    scene = composition.scene
    rows = {}
    for group in scene.stations:
        rows.setdefault((group.parent_id, group.side), group)
    ordered = sorted(rows.items(), key=lambda item: (item[0][1], item[0][0]))
    gaps = {frozenset(identities): distance for identities, distance in scene.row_gaps}
    clauses = []
    for (parent, side), group in ordered:
        members = sorted(group.members,
                         key=lambda member: (member.fraction is None,
                                             member.fraction if member.fraction is not None else Decimal(0),
                                             member.entity_id))
        if not members:
            continue
        names = [context.labels.get(member.entity_id, member.entity_id) for member in members]
        ends = []
        for member in members:
            end = _end_name(member.fraction, group.axis)
            label = context.labels.get(member.entity_id, member.entity_id)
            ends.append(f'{label} near its {end} end' if end else label)
        gap = gaps.get(frozenset(member.entity_id for member in members)) if len(members) == 2 else None
        text = (f'{_join(names)} stand along the '
                f'{_SIDE_NAMES.get((side or "").lower(), (side or "").lower())} long edge of '
                f'{_the(context.labels.get(parent, "the room"))}, {_join(ends)}')
        if gap is not None:
            text += f', {gap} m apart'
        text += '.'
        directions = [f'{context.labels.get(member.entity_id)}\'s torso faces '
                      f'{member.body_direction.lower()}'
                      for member in members if member.body_direction]
        if group.mutual_pairs:
            text += ' They face each other along the worktop'
            text += (', ' + ' and '.join(directions) + '.') if directions else '.'
        elif directions:
            same = len({member.body_direction for member in members}) == 1
            if same:
                text += (f' Both face the worktop, their torsos turned '
                         f'{members[0].body_direction.lower()}.')
            else:
                text += f' Both face the worktop, {_join(directions)}.'
        clauses.append(Clause(text, group.fact_ids, 'staging'))
    opposite = []
    by_side = {side: group.members for (_, side), group in ordered}
    for member in by_side.get('north', ()):
        for other in by_side.get('south', ()):
            if (member.fraction is not None and other.fraction is not None
                    and abs(member.fraction - other.fraction) <= Decimal('0.10')):
                opposite.append((context.labels.get(member.entity_id),
                                 context.labels.get(other.entity_id)))
    if opposite:
        pieces = [f'{first} stands directly opposite {second}' for first, second in opposite]
        clauses.append(Clause(' and '.join(pieces) + ' across the worktop.', (), 'staging'))
    edges = [edge for _, _, _, edge in scene.station_details]
    if edges:
        low, high = min(edges), max(edges)
        text = (f'They stand about {low} m back from the long edge' if low == high
                else f'They stand between {low} and {high} m back from the long edges')
        clauses.append(Clause(text + '.', (), 'staging'))
    clauses.append(Clause('These stations and body orientations stay fixed for the whole take.',
                          (), 'staging'))
    return tuple(clauses)


# ---------------------------------------------------------------------------
# Appendix-style language constructions.
# ---------------------------------------------------------------------------

_DIRECTION_VECTORS = {
    'north': (0.0, -1.0), 'south': (0.0, 1.0), 'east': (1.0, 0.0), 'west': (-1.0, 0.0),
    'north-east': (0.707, -0.707), 'north-west': (-0.707, -0.707),
    'south-east': (0.707, 0.707), 'south-west': (-0.707, 0.707),
}
_PART_NAMES = {
    'head': 'head', 'neck and shoulders': 'shoulders', 'chest': 'chest',
    'abdomen and waist': 'waist', 'pelvis': 'hips', 'thighs': 'thighs',
    'knees': 'knees', 'lower legs': 'lower legs', 'feet': 'feet',
}


def _vector(direction):
    return _DIRECTION_VECTORS.get((direction or '').lower(), (0.0, 0.0))


def _dot(first, second):
    return first[0] * second[0] + first[1] * second[1]


def _centimetres(value):
    value = Decimal(value)
    cm = value * 100
    if abs(cm) < 100:
        return f'{int(cm)} cm'
    return f'{value} m'


def _opposite_words(direction):
    opposite = _opposite(direction)
    if not opposite:
        return ''
    parts = opposite.split('-')
    return ' and '.join(parts)


def _angle_phrase(angle):
    if angle == 'profile':
        return 'in profile'
    if angle == 'frontal':
        return 'frontally'
    if angle == 'rear':
        return 'from behind'
    if angle:
        return f'in a {angle} angle'
    return ''


def _shot_kind(shot):
    views = list(shot.characters)
    if len(views) == 1:
        return 'single'
    ordered = sorted(views, key=lambda view: view.centre_depth or Decimal('999'))
    if len(views) == 2:
        near, far = ordered
        if (near.centre_depth is not None and far.centre_depth is not None
                and near.centre_depth < far.centre_depth * Decimal('0.75')
                and (near.x0 <= 20 or near.x1 >= 80)):
            return 'ots'
        return 'pair'
    return 'group'


def _size_word(shot):
    heights = [view.height for view in shot.characters]
    if not heights:
        return 'medium'
    height = max(heights)
    if len(shot.characters) > 1:
        if height >= 85:
            return 'close'
        if height >= 70:
            return 'medium'
        return ''
    if height >= 85:
        return 'close'
    if height >= 55:
        return 'medium close'
    if height >= 35:
        return 'medium'
    return 'wide'


def _motion_clause(camera):
    move = camera.moves[0] if camera.moves else None
    fov_from, fov_to = camera.fov_from, camera.fov_to
    if move and move.fov_from is not None and move.fov_to is not None:
        fov_from, fov_to = move.fov_from, move.fov_to
    fov = None
    if fov_from is not None and fov_to is not None and fov_to != fov_from:
        verb = 'narrows' if fov_to < fov_from else 'widens'
        fov = f'{verb} from {fov_from}° to {fov_to}°'
    if move is None or move.static:
        if fov:
            return f'The camera is static while the lens {fov}.'
        return 'The camera holds a static shot.'
    look = _vector(camera.direction)
    basis = (float(camera.basis_x or 0), float(camera.basis_z or 0))
    parts = []
    if move.distance_m is not None and move.toward:
        movement = _vector(move.toward)
        if (move.subject_id is not None and move.subject_from is not None
                and move.subject_to is not None and move.subject_to < move.subject_from):
            parts.append(f'pushes in about {_centimetres(move.subject_from - move.subject_to)}')
        elif _dot(movement, look) > 0.8:
            parts.append(f'pushes in about {_centimetres(move.distance_m)}')
        elif _dot(movement, look) < -0.8:
            parts.append(f'pulls back about {_centimetres(move.distance_m)}')
        else:
            screen = movement[0] * basis[0] + movement[1] * basis[1]
            side = 'right' if screen > 0 else 'left'
            parts.append(f'tracks {side} by {_centimetres(move.distance_m)}')
    if move.turn_deg is not None and move.turn_toward:
        parts.append(f'turns {move.turn_deg}° toward the {move.turn_toward}')
    if not parts:
        parts.append('drifts slightly')
    text = 'The camera ' + _join(parts)
    if fov:
        text += f' while the lens {fov}'
    return text + '.'


def _fov_clause(camera):
    move = camera.moves[0] if camera.moves else None
    fov_from, fov_to = camera.fov_from, camera.fov_to
    if move and move.fov_from is not None and move.fov_to is not None:
        fov_from, fov_to = move.fov_from, move.fov_to
    if fov_from is None:
        return None
    if fov_to is not None and fov_to != fov_from:
        return None
    return f'The vertical field of view is {fov_from}°.'


def _camera_v2(shot, context, index):
    camera = shot.camera
    if context.scene_type != 'INTERIOR' and not shot.characters:
        opening = Clause(f'[Shot {index + 1}] {_time_text(shot.start_s)}–{_time_text(shot.end_s)}.', (), 'camera')
        details = []
        if camera.height_m is not None:
            details.append(f'Y {camera.height_m} m {_height_reference(context)}')
        if camera.direction:
            details.append(f'looking {camera.direction}')
        clauses = [opening]
        if details:
            clauses.append(Clause('The camera is ' + ', '.join(details) + '.', (), 'camera'))
        movement = _motion_clause(camera)
        if movement:
            clauses.append(Clause(movement, (), 'camera'))
        fov = _fov_clause(camera)
        if fov:
            clauses.append(Clause(fov, (), 'camera'))
        return tuple(clauses)
    kind = _shot_kind(shot)
    size = _size_word(shot)
    direction = camera.direction or ''
    opposite = _opposite_words(direction)
    subject = next((view for view in shot.characters
                    if view.entity_id == camera.subject_id), None)
    label = context.labels.get(camera.subject_id) if camera.subject_id else None
    if kind == 'single' and subject is not None:
        pronoun = context.pronouns.get(subject.entity_id, 'they')
        side = subject.side or ''
        if side.startswith('anatomical'):
            origin = f'from {_poss(pronoun)} {side}'
        elif side == 'rear':
            origin = 'from behind'
        elif side == 'front':
            origin = 'from the front'
        else:
            origin = f'from {_poss(pronoun)} {side}' if side else ''
        angle = subject.angle or ''
        detail = f'a {size} view of {label} {origin}, {_angle_phrase(angle)}'
    elif kind == 'ots':
        ordered = sorted(shot.characters, key=lambda view: view.centre_depth or Decimal('999'))
        near, far = ordered
        side = 'right' if near.x1 >= 80 else 'left'
        detail = (f'an over-the-shoulder view past the cropped {side} shoulder of '
                  f'{context.labels.get(near.entity_id)} at the extreme {side}, looking '
                  f'{direction} at {context.labels.get(far.entity_id)}')
    elif kind == 'pair':
        detail = f'a two-shot from the {_opposite(direction)}'
    else:
        prefix = f'{size} ' if size else ''
        level = ('eye-level ' if camera.height_m is not None
                 and Decimal('1.4') <= camera.height_m <= Decimal('1.8') else '')
        detail = f'a {level}{prefix}group view from the {_opposite(direction)}'
    detail = detail.replace('a eye-level', 'an eye-level')
    if index == 0:
        first = Clause(f'[Shot 1] {_none(detail)}.', (), 'camera')
    else:
        first = Clause(f'[Shot {index + 1}] At {_time_text(shot.start_s)}, the camera cuts to '
                       f'{detail}.', (), 'camera')
    clauses = [first]
    anchor = ''
    if camera.anchor_parent is not None:
        parent = _the(context.labels.get(camera.anchor_parent, 'worktop'))
        if camera.anchor_where == 'corner' and camera.anchor_end and camera.anchor_side:
            anchor = f'at the {camera.anchor_side}-{camera.anchor_end} corner of {parent}'
        elif camera.anchor_where == 'end' and camera.anchor_end:
            anchor = f'close to the {camera.anchor_end} end of {parent}'
        elif camera.anchor_where == 'above':
            anchor = f'over {parent} footprint'
    height = f'{camera.height_m} m {_height_reference(context)}' if camera.height_m is not None else ''
    if kind == 'single' and subject is not None:
        pronoun = context.pronouns.get(subject.entity_id, 'they')
        eye = (f', about {camera.eye_distance} m from {_poss(pronoun)} eye'
               if camera.eye_distance is not None else '')
        clauses.append(Clause(
            f'The camera is {height} {opposite} of {label}, {anchor}, looking {direction} at '
            f'{_object(pronoun)}{eye}.', (), 'camera'))
    else:
        clauses.append(Clause(
            f'The camera is {height} {anchor}, looking {direction} across the worktop.',
            (), 'camera'))
    clauses.append(Clause(_motion_clause(camera), (), 'camera'))
    fov = _fov_clause(camera)
    if fov:
        clauses.append(Clause(fov, (), 'camera'))
    return tuple(clauses)


def _canonical_parts(parts):
    values = []
    for group in parts:
        for item in group.split(', '):
            item = item.strip().lower()
            name = _PART_NAMES.get(item)
            if name and name not in values:
                values.append(name)
    return values


def _ordered_parts(values):
    order = ['head', 'shoulders', 'chest', 'waist', 'hips', 'thighs', 'knees',
             'lower legs', 'feet']
    return sorted(set(values), key=lambda name: order.index(name) if name in order else 99)


def _part_verb(parts):
    plural = {'shoulders', 'hips', 'thighs', 'knees', 'lower legs', 'feet'}
    return 'are' if len(parts) != 1 or parts[0] in plural else 'is'


def _visibility_text(view, context, scene):
    pronoun = context.pronouns.get(view.entity_id, 'they')
    visible = _ordered_parts(_canonical_parts(view.visible_parts + view.boundary_parts))
    boundary = _canonical_parts(view.boundary_parts)
    hidden = view.hidden_parts
    continue_edges = view.continues
    head_visible = 'head' in visible
    pieces = []
    if hidden:
        if visible:
            pieces.append(f'{_poss(pronoun)} {_join(visible)} {_part_verb(visible)} in frame')
        occluders = _occluders(context, view, scene)
        if occluders:
            pieces.append(f'{_join(occluders)} hides the rest')
        else:
            pieces.append('the rest falls outside the frame')
        if view.visible_fraction is not None and view.visible_fraction < 100:
            pieces.append(f'about {view.visible_fraction}% of {_poss(pronoun)} figure is exposed')
    elif continue_edges:
        if visible and 'feet' not in visible:
            pieces.append(f'{_poss(pronoun)} {_join(visible)} {_part_verb(visible)} in frame')
        if head_visible:
            pieces.append(f'{_poss(pronoun)} body runs off the {_join(continue_edges)} edge')
        else:
            pieces.append(f'{_poss(pronoun)} figure is cut by the frame')
    elif head_visible:
        pieces.append(f'{_poss(pronoun)} whole figure is in frame')
    else:
        pieces.append(f'{_poss(pronoun)} figure is partly outside the frame')
    return '; '.join(pieces)


def _screen_third(view):
    centre = (view.x0 + view.x1) / 2
    if view.x0 <= 5:
        return 'at the extreme left'
    if view.x1 >= 95:
        return 'at the extreme right'
    if centre < 33:
        return 'on the left'
    if centre > 67:
        return 'on the right'
    if view.x0 < 45 and view.x1 > 55:
        return 'in the centre'
    return 'left of centre' if centre < 50 else 'right of centre'


def _image_place(view):
    place = _screen_third(view)
    mapping = {
        'at the extreme left': 'at the extreme left of the image',
        'at the extreme right': 'at the extreme right of the image',
        'on the left': 'on the left of the image',
        'on the right': 'on the right of the image',
        'in the centre': 'in the centre of the image',
        'left of centre': 'left of screen centre',
        'right of centre': 'right of screen centre',
    }
    return mapping.get(place, place)


def _cast_member(view, context, scene, lead, attention, depth_note, station, full_numbers=False):
    pronoun = context.pronouns.get(view.entity_id, 'they')
    subject = _none(_subject(pronoun))
    span = _range_text(view.x0, view.x1, *view.bounds_lt[:2])
    head = ('head at the top edge' if view.y0 <= 1
            else f'head near {view.y0}% of frame height')
    depth = f', about {view.centre_depth} m from the camera' if depth_note and view.centre_depth is not None else ''
    view_text = _view_phrase(view, pronoun)
    screen = _screen_phrase(view, pronoun)
    body = view.body or ''
    facing = context.labels.get(view.facing_id) if view.facing_id else None
    body_parts = []
    if screen:
        body_parts.append(f'{_poss(pronoun)} body angled {screen}')
    if body:
        body_parts.append(f'directed {body}' + (f' toward {facing}' if facing else ''))
    body_text = ''
    if body_parts:
        body_text = ', ' + ' and '.join(body_parts)
    narrow = (view.x1 - view.x0 <= Decimal('2')
              or (view.x1 - view.x0 <= Decimal('12') and (view.x0 <= 2 or view.x1 >= 98)))
    details = []
    if full_numbers:
        details.append(head)
        details.append(f'reading {view.height}% of frame height')
    if depth:
        details.append(depth[2:])
    tail = ', ' + ', '.join(details) if details else ''
    if narrow:
        station_text = f', {station}' if station else ''
        text = (f'{lead}{_subject_ref(context, view.entity_id)} shows only as a narrow fragment '
                f'{_image_place(view)}{station_text}, seen {view_text}{body_text}.')
        text += f' {subject} occupies {span} of frame width, with {_poss(pronoun)} {head}{depth}.'
    else:
        location = f' {station}' if station else f' {_image_place(view)}'
        text = (f'{lead}{_subject_ref(context, view.entity_id)} stands{location}, seen '
                f'{view_text}{body_text}.')
        text += f' {subject} occupies {span} of frame width{tail}.'
    if attention:
        targets = []
        for identity in attention:
            target = context.labels.get(identity)
            if target is None:
                continue
            targets.append(target if identity in context.subjects else _the(target))
        if targets:
            text += f' {_none(_poss(pronoun))} attention stays on {_join(targets)}.'
    text += ' ' + _none(_visibility_text(view, context, scene)) + '.'
    return Clause(text, (view.fact_id,), f'staging {view.entity_id}')


def _plane_key(view, zones, depths):
    for zone in ('foreground', 'midground', 'background'):
        if zone in zones.get(view.entity_id, ()):
            return zone
    values = [depth for depth in depths if depth is not None]
    if view.centre_depth is None or len(values) < 2:
        return 'midground'
    low, high = min(values), max(values)
    if high == low:
        return 'midground'
    if view.centre_depth <= low + (high - low) / 3:
        return 'foreground'
    if view.centre_depth >= low + (high - low) * 2 / 3:
        return 'background'
    return 'midground'


def _cast_v2(shot, composition, context, gaze):
    scene = composition.scene
    views = list(shot.characters)
    clauses = []
    words = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six'}
    clauses.append(Clause(
        f'Exactly {words.get(len(views), len(views))} '
        f'{"person is" if len(views) == 1 else "people are"} visible.', (), 'cast'))
    zones = dict(shot.zones)
    depths = [view.centre_depth for view in views]
    planes = {view.entity_id: _plane_key(view, zones, depths) for view in views}
    groups = {'foreground': [], 'midground': [], 'background': []}
    for view in views:
        groups[planes[view.entity_id]].append(view)
    plane_names = {'foreground': 'foreground', 'midground': 'middle distance',
                   'background': 'background'}
    station_of = {}
    for group in scene.stations:
        for member in group.members:
            station_of[member.entity_id] = (group, member)
    nearest = min((view for view in views if view.centre_depth is not None),
                  key=lambda view: view.centre_depth, default=views[0])
    common = None
    if len(views) > 1:
        values = [gaze.get(view.entity_id) for view in views]
        if values[0] and all(value == values[0] for value in values):
            common = values[0]
    previous = None
    for plane in ('foreground', 'midground', 'background'):
        members = sorted(groups[plane], key=lambda view: view.x0)
        for index, view in enumerate(members):
            if plane == 'foreground':
                lead = ''
            elif index == 0:
                lead = ('In the background, ' if plane == 'background'
                        else 'Farther back, ')
            else:
                if previous is not None and view.x0 >= previous.x1:
                    lead = f'To {_poss(context.pronouns.get(previous.entity_id, "they"))} right, '
                elif previous is not None and view.x1 <= previous.x0:
                    lead = f'To {_poss(context.pronouns.get(previous.entity_id, "they"))} left, '
                else:
                    lead = 'Beside them, '
            station = ''
            group_info = station_of.get(view.entity_id)
            if group_info is not None:
                station = _station_phrase(group_info[0], group_info[1], context)
            depth_note = view is nearest or view.x1 - view.x0 <= Decimal('12')
            clauses.append(_cast_member(view, context, scene, lead,
                                        None if common else gaze.get(view.entity_id),
                                        depth_note, station,
                                        full_numbers=(plane == 'foreground' or view is nearest)))
            previous = view
    if common:
        targets = []
        for identity in common:
            target = context.labels.get(identity)
            if target is None:
                continue
            targets.append(target if identity in context.subjects else _the(target))
        if targets:
            subject = 'All four' if len(views) == 4 else 'Both' if len(views) == 2 else 'They'
            clauses.append(Clause(f'{subject} keep their attention on {_join(targets)}.', (), 'staging'))
    changes = [change for change in shot.scale_changes
               if change.entity_id in {view.entity_id for view in views}]
    if changes:
        pieces = []
        previous_verb = None
        for index, change in enumerate(changes):
            label = context.labels.get(change.entity_id, change.entity_id)
            verb = 'grows' if change.end_height > change.start_height else 'shrinks'
            if index == 0:
                pieces.append(f'{label} {verb} from {change.start_height}% to '
                              f'{change.end_height}% of frame height')
            elif verb == previous_verb:
                pieces.append(f'{label} from {change.start_height}% to {change.end_height}%')
            else:
                pieces.append(f'{label} {verb} from {change.start_height}% to {change.end_height}%')
            previous_verb = verb
        clauses.append(Clause(_join(pieces) + ' during the shot.', (), 'scale'))
    small = [view for view in views if view.height < nearest.height * Decimal('0.6')
             and view.entity_id != nearest.entity_id]
    if small:
        clauses.append(Clause(
            f'In projection {_join([context.labels.get(view.entity_id) for view in small])} '
            f'{"is" if len(small) == 1 else "are"} much smaller than '
            f'{context.labels.get(nearest.entity_id)}.', (), 'scale'))
    return tuple(clauses)


def _lateral_value(lateral):
    if not lateral:
        return Decimal('0'), 'centreline'
    match = re.match(r'([\d.]+) m toward (north|south) of the centreline', lateral)
    if not match:
        return Decimal('0'), 'centreline'
    return Decimal(match[1]), match[2]


def _signed_lateral(lateral):
    value, side = _lateral_value(lateral)
    if side == 'south':
        return value
    if side == 'north':
        return -value
    return Decimal('0')


_INSTRUMENT_HEADS = (('manipulator', 'manipulator'),
                     ('containment chamber', 'containment chamber'),
                     ('scanner', 'sample scanner'),
                     ('terminal', 'analysis terminal'),
                     ('artefact', 'artefact'))


def _instrument_ref(label, scene, context):
    low = label.lower()
    for key, short in _INSTRUMENT_HEADS:
        if key in low:
            count = sum(1 for identity, _, _ in scene.instruments
                        if key in context.labels.get(identity, '').lower())
            if count == 1:
                return 'the ' + short
    return _the(label)


def _transverse_relations(identities, scene, context):
    placements = {identity: lateral for identity, _, lateral in scene.instruments}
    along = {identity: value for identity, value, _ in scene.instruments}
    candidates = []
    for index, first in enumerate(identities):
        for second in identities[index + 1:]:
            if first not in placements or second not in placements:
                continue
            _, first_side = _lateral_value(placements[first])
            _, second_side = _lateral_value(placements[second])
            if first_side == second_side == 'centreline':
                continue
            first_z = _signed_lateral(placements[first])
            second_z = _signed_lateral(placements[second])
            distance = abs(first_z - second_z)
            if distance < Decimal('0.1'):
                continue
            if first_side == 'centreline':
                subject, other, subject_z, other_z = second, first, second_z, first_z
            elif second_side == 'centreline':
                subject, other, subject_z, other_z = first, second, first_z, second_z
            elif abs(first_z) >= abs(second_z):
                subject, other, subject_z, other_z = first, second, first_z, second_z
            else:
                subject, other, subject_z, other_z = second, first, second_z, first_z
            axis_gap = abs(along.get(first, Decimal('0')) - along.get(second, Decimal('0')))
            direction = 'south' if subject_z > other_z else 'north'
            candidates.append((axis_gap, distance, subject, other, direction))
    if not candidates:
        return []
    _, distance, subject, other, direction = min(candidates)
    return [f'{_instrument_ref(context.labels.get(subject, subject), scene, context)} lies '
            f'{distance} m {direction} of '
            f'{_instrument_ref(context.labels.get(other, other), scene, context)}']


def _axis_number(value):
    return format(Decimal(value).normalize(), 'f')


def _axis_point(point):
    return f'X {_axis_number(point[0])}%, Y {_axis_number(point[1])}%'


def _axis_phrase(axis):
    """Describe the projected axis as screen geometry, not as physical depth."""
    if axis is None:
        return 'runs across the worktop'
    if axis.kind == 'outside':
        return ('lies entirely outside this frame; it is off-frame geometry, '
                'not a visible screen edge')
    if axis.near_xy is None or axis.far_xy is None:
        return 'runs across the worktop'
    near, far = axis.near_xy, axis.far_xy
    orientation = axis.orientation or 'diagonal'
    horizontal_span = None
    if orientation == 'horizontal':
        left, right = (near, far) if near[0] <= far[0] else (far, near)
        if abs(left[1] - right[1]) <= Decimal('1'):
            direction_text = 'horizontally across the image'
            horizontal_span = (f'from X {_axis_number(left[0])}% to X {_axis_number(right[0])}%, '
                               f'at Y {_axis_number((left[1] + right[1]) / 2)}%')
        else:
            direction_text = 'roughly horizontally across the image'
            horizontal_span = f'from {_axis_point(left)} to {_axis_point(right)}'
    elif orientation == 'vertical':
        updown = axis.vertical_direction or ('upward' if far[1] < near[1] else 'downward')
        direction_text = f'nearly vertically {updown}'
    else:
        words = ['diagonally']
        if axis.vertical_direction:
            words.append(axis.vertical_direction)
        if axis.direction:
            words.append(f'toward screen-{axis.direction}')
        direction_text = ' '.join(words)

    if axis.kind == 'inside':
        if horizontal_span is not None:
            return f'runs {direction_text}, {horizontal_span}'
        return f'runs {direction_text}, from {_axis_point(near)} to {_axis_point(far)}'
    if axis.kind == 'enters':
        if orientation == 'horizontal':
            return (f'enters the frame at {_axis_point(near)} and runs horizontally to '
                    f'{_axis_point(far)}; the nearer end lies outside the frame')
        return (f'enters the frame at {_axis_point(near)} and runs {direction_text} to '
                f'{_axis_point(far)}; the nearer end lies outside the frame')
    if axis.kind == 'leaves':
        return (f'starts at {_axis_point(near)} and leaves the frame at {_axis_point(far)}, '
                f'running {direction_text}')
    if axis.kind == 'crosses':
        return (f'crosses the frame from {_axis_point(near)} to {_axis_point(far)}, '
                f'running {direction_text}')
    return f'runs {direction_text}'


def _instrument_clause(shot, scene, context):
    views = _visible(shot)
    anchor = scene.anchor_id
    anchor_view = views.get(anchor) if anchor else None
    if anchor_view is None:
        order = [identity for identity in scene.above if identity in views]
        if not order:
            return ()
        pieces = []
        for identity in order:
            view = views[identity]
            qualifier = 'approximately ' if not view.raster else ''
            pieces.append(f'{_the(context.labels.get(identity, identity))} {qualifier}at '
                          f'{_range_text(view.x0, view.x1, *view.bounds_lt[:2])} of frame width')
        if len(order) == 1 and views[order[0]].x1 - views[order[0]].x0 <= Decimal('5'):
            view = views[order[0]]
            if view.x1 >= 90:
                corner = 'at the bottom-right corner'
            elif view.x0 <= 10:
                corner = 'at the bottom-left corner'
            else:
                corner = 'at the edge of the frame'
            return (Clause(
                f'A sliver of {_the(context.labels.get(order[0], order[0]))} shows '
                f'{"approximately " if not view.raster else ""}{corner}.', (),
                'environment'),)
        verb = 'remains' if len(pieces) == 1 else 'remain'
        return (Clause(f'Of the worktop instruments, {_join(pieces)} {verb} in view.', (),
                       'environment'),)
    label = context.labels.get(anchor)
    span = _range_text(anchor_view.x0, anchor_view.x1, *anchor_view.bounds_lt[:2])
    axis = shot.axis if shot.axis and shot.axis.entity_id == anchor else None
    axis_subject = ('The workstation' if label and 'workstation' in label.lower()
                    else f'The {_lower(label)}')
    clauses = [Clause(
        f'{_none(_the(label))} fills the lower part of the frame.',
        (anchor_view.fact_id,), 'environment')]
    clauses.append(Clause(
        f"{axis_subject}'s projected longitudinal axis {_axis_phrase(axis)}.",
        (), 'environment'))
    clauses.append(Clause(
        f'It spans {span} of frame width, its visible surface reaching about '
        f'{anchor_view.y0}% of image height.', (), 'environment'))
    places = {identity: (along, lateral) for identity, along, lateral in scene.instruments}
    ordered = [identity for identity in scene.order if identity in views]
    if ordered:
        group_parts = []
        for key in ('west', 'centre', 'east'):
            members = [(identity, places.get(identity, (None, None))[0])
                       for identity in ordered
                       if (places.get(identity, (None, None))[0] is not None
                           and ((key == 'west' and places[identity][0] <= 30)
                                or (key == 'centre' and 30 < places[identity][0] < 70)
                                or (key == 'east' and places[identity][0] >= 70)))]
            if not members:
                continue
            labels = [_instrument_ref(context.labels.get(identity, identity), scene, context)
                      for identity, _ in members]
            first_view = min((views[identity] for identity, _ in members), key=lambda view: view.x0)
            along = members[0][1]
            end = ('toward the western end' if along <= 30
                   else 'toward the eastern end' if along >= 70 else 'at the centre')
            group_parts.append((_join(labels), f'{end}, {_image_place(first_view)}'))
        if group_parts:
            rendered = [f'{labels} is {position}' if index == 0 else f'{labels} {position}'
                        for index, (labels, position) in enumerate(group_parts)]
            clauses.append(Clause(f'On the worktop, {"; ".join(rendered)}.', (), 'environment'))
        across = _transverse_relations(ordered, scene, context)
        if across:
            clauses.append(Clause('Across the worktop, ' + _join(across) + '.', (), 'environment'))
        hidden = {}
        for identity in ordered:
            occluders = tuple(_occluders(context, views[identity], scene))
            if occluders:
                hidden.setdefault(occluders, []).append(
                    _the(context.labels.get(identity, identity)))
        for occluders, labels in hidden.items():
            verb = 'are' if len(labels) > 1 else 'is'
            clauses.append(Clause(f'{_none(_join(labels))} {verb} partly behind '
                                  f'{_join(occluders)}.', (), 'environment'))
    return tuple(clauses)


def _opening_span_phrase(x0, x1):
    if x0 <= 1:
        return 'the left side'
    if x1 >= 99:
        return 'the right side'
    centre = (x0 + x1) / 2
    if centre < 33:
        return 'the left third'
    if centre > 67:
        return 'the right third'
    return 'the centre'


def _opening_portion(opening):
    width = opening.x1 - opening.x0
    if opening.x0 <= 5 and width >= 60:
        return 'the left two-thirds'
    if opening.x1 >= 95 and width >= 60:
        return 'the right two-thirds'
    return f'{_range_text(opening.x0, opening.x1)} of the frame'


def _flank_wall(shot, opening, scene):
    if opening is None:
        return None
    for wall in shot.objects:
        if not wall.raster or wall.entity_id not in scene.walls:
            continue
        if opening.x1 <= wall.x0 <= opening.x1 + 8:
            return wall.entity_id
        if opening.x0 - 8 <= wall.x1 <= opening.x0:
            return wall.entity_id
    return None


def _opening_beyond(opening, shot, scene, context, exclude=None):
    entries = [(identity, context.labels.get(identity), first, second)
               for identity, first, second in opening.beyond
               if context.labels.get(identity)]
    if not entries:
        return ''
    sides = _wall_sides(scene)
    walls = [item for item in entries if item[0] in scene.walls and item[0] != exclude]
    walls.sort(key=lambda item: (item[3], item[2]), reverse=True)
    primary = walls[0] if walls else None
    near = next((item for item in walls[1:]
                 if primary is not None and item[3] < primary[2]), None)
    views = {view.entity_id: view for view in shot.objects}
    wall_children = dict(scene.wall_children)
    child_wall = {}
    for wall, children in scene.wall_children:
        for child in children:
            child_wall[child] = wall

    def phrase(view):
        label = context.labels.get(view.entity_id, view.entity_id)
        qualifier = 'approximately ' if not view.raster else ''
        span = _range_text(view.x0, view.x1, *view.bounds_lt[:2])
        piece = f'{_the(label)} {qualifier}at {span} of frame width'
        if view.y0 > 10 or view.y1 < 90:
            piece += f' between {view.y0}% and {view.y1}% of frame height'
        occluders = _occluders(context, view, scene)
        if occluders:
            piece += f', partly hidden by {_join(occluders)}'
        if view.visible_fraction is not None and view.visible_fraction < 100:
            piece += f', {view.visible_fraction}% visible'
        return piece

    groups = {}
    unattached = []
    for identity, _, _, _ in entries:
        if identity in scene.walls or identity not in views:
            continue
        context_view = views[identity]
        if context_view.visible_area is not None and context_view.visible_area < Decimal('0.3') \
                and context_view.x1 - context_view.x0 < Decimal('3'):
            continue
        if not context_view.raster and context_view.visible_area is None \
                and context_view.x1 - context_view.x0 < Decimal('3'):
            continue
        wall = child_wall.get(identity)
        if wall is not None:
            groups.setdefault(wall, []).append(context_view)
        else:
            unattached.append(context_view)

    handled = {view.entity_id for group in groups.values() for view in group}
    fallback_walls = [item[0] for item in walls]
    if exclude is not None and exclude not in fallback_walls:
        fallback_walls.append(exclude)
    for wall_id in fallback_walls:
        for child in wall_children.get(wall_id, ()):
            if child in handled or child not in views:
                continue
            view = views[child]
            if not view.raster or view.x1 <= opening.x0 or view.x0 >= opening.x1:
                continue
            if view.visible_area is not None and view.visible_area < Decimal('0.3') \
                    and view.x1 - view.x0 < Decimal('3'):
                continue
            groups.setdefault(wall_id, []).append(view)
            handled.add(child)

    def group_text(children):
        children.sort(key=lambda view: view.x0)
        pieces = []
        index = 0
        while index < len(children):
            first = children[index]
            block = [first]
            end = first.x1
            index += 1
            while index < len(children) and children[index].x0 < end:
                block.append(children[index])
                end = max(end, children[index].x1)
                index += 1
            if len(block) == 1:
                pieces.append(phrase(block[0]))
            else:
                pieces.append(_join(phrase(view) for view in block) +
                              ' overlap on screen; no left-to-right order is asserted')
        return _join(pieces)

    parts = []
    if primary is not None:
        parts.append(f'the {_lower(_wall_name(scene, context, primary[0], sides))}'
                     f'{_picture_ref(context, primary[0])} lies '
                     f'{primary[2]}–{primary[3]} m beyond the opening plane')
        primary_views = groups.pop(primary[0], [])
        if primary_views:
            parts.append('against it are ' + group_text(primary_views))
    ordered = [item for item in walls if item is not primary and item is not near]
    if primary is None:
        ordered = [item for item in walls if item is not near]
    for wall in ordered:
        parts.append(f'the {_lower(_wall_name(scene, context, wall[0], sides))}'
                     f'{_picture_ref(context, wall[0])} is also beyond')
        children = groups.pop(wall[0], [])
        if children:
            parts.append(f'against it are {group_text(children)}')
    if near is not None:
        parts.append(f'the {_lower(_wall_name(scene, context, near[0], sides))}'
                     f'{_picture_ref(context, near[0])} stands {near[2]}–{near[3]} m beyond')
        children = groups.pop(near[0], [])
        if children:
            parts.append(f'against it are {group_text(children)}')
    for wall, children in groups.items():
        parts.append(f'against the {_lower(_wall_name(scene, context, wall, sides))} are '
                     f'{group_text(children)}')
    if unattached:
        parts.append('through the opening are ' + group_text(unattached))
    unplaced = [item for item in entries
                if item[0] not in scene.walls and item[0] not in views
                and item[0] not in context.subjects and item[0] != exclude]
    if unplaced:
        parts.append(_join(f'the {_the(item[1])} is also beyond' for item in unplaced[:2]))
    return 'through it ' + '; '.join(parts)


def _opening_v2(shot, scene, context):
    opening = shot.opening
    if opening is None:
        return ()
    label = context.labels.get(opening.entity_id, 'the opening')
    candidates = [view for view in shot.characters
                  if view.x0 < opening.x1 and view.x1 > opening.x0]
    behind = min(candidates, key=lambda view: view.centre_depth or Decimal('999')) if candidates else None
    lead = f'Behind {context.labels.get(behind.entity_id)}, ' if behind is not None else ''
    text = (f'{lead}{_the(label)}{_picture_ref(context, opening.entity_id)} occupies '
            f'{_opening_span_phrase(opening.x0, opening.x1)}, '
            f'{_range_text(opening.x0, opening.x1)} of the frame')
    if opening.y0 <= 1 and opening.y1 >= 99:
        text += ' at full height'
    if opening.x0 <= 1:
        text += ', reaching the left edge'
    elif opening.x1 >= 99:
        text += ', reaching the right edge'
    beyond = _opening_beyond(opening, shot, scene, context,
                             exclude=_flank_wall(shot, opening, scene))
    if beyond:
        text += '; ' + beyond
    text += '.'
    clauses = [Clause(text, (), 'environment')]
    flank = _flank_wall(shot, opening, scene)
    if flank is not None:
        wall = next((view for view in shot.objects if view.entity_id == flank), None)
        if wall is not None:
            flank_name = _wall_name(scene, context, flank)
            if wall.x0 >= opening.x1:
                text = (f'To its right, {_the(flank_name)} closes the frame '
                        f'from {wall.x0}% to {wall.x1}%.')
            else:
                text = (f'To its left, {_the(flank_name)} closes the frame '
                        f'from {wall.x0}% to {wall.x1}%.')
            clauses.append(Clause(text, (wall.fact_id,), 'environment'))
    return tuple(clauses)


def _nearest_subject(view, shot):
    subjects = list(shot.characters)
    if not subjects:
        return None
    def gap(subject):
        if view.x1 < subject.x0:
            return subject.x0 - view.x1
        if subject.x1 < view.x0:
            return view.x0 - subject.x1
        return Decimal('0')
    return min(subjects, key=lambda subject: (gap(subject), subject.centre_depth or Decimal('999')))


def _background_relation(view, subject, context):
    if subject is None:
        return _screen_third(view)
    name = context.labels.get(subject.entity_id)
    if view.x1 <= subject.x0:
        return f"to {name}'s left"
    if view.x0 >= subject.x1:
        return f"to {name}'s right"
    return f'behind {name}'


def _backdrop_clauses(shot, scene, context, opening):
    views = _visible(shot)
    sides = _wall_sides(scene)
    excluded = set()
    if opening is not None:
        excluded.add(opening.entity_id)
        excluded.update(identity for identity, _, _ in opening.beyond)
        flank = _flank_wall(shot, opening, scene)
        if flank is not None:
            excluded.add(flank)
    walls = [view for view in shot.objects
             if view.raster and view.entity_id in scene.walls and view.entity_id not in excluded]
    walls.sort(key=lambda view: (view.visible_area or Decimal('0'), view.x0), reverse=True)
    clauses = []
    children = dict(scene.wall_children)
    anchor_id = scene.anchor_id
    reserved = set(scene.above)
    reserved.update(child for child, _ in scene.inside)
    reserved.update(scene.walls)
    if anchor_id is not None:
        reserved.add(anchor_id)
    if opening is not None:
        reserved.add(opening.entity_id)
        reserved.update(identity for identity, _, _ in opening.beyond)
    for wall in walls[:2]:
        label = _wall_name(scene, context, wall.entity_id, sides)
        child_views = [views[child] for child in children.get(wall.entity_id, ())
                       if child in views and views[child].raster and child not in excluded
                       and (views[child].visible_area or 0) >= Decimal('0.5')]
        child_views.sort(key=lambda view: view.x0)
        if not child_views and (wall.x0 <= 25 or wall.x1 >= 75):
            for view in shot.objects:
                if (view.raster and view.entity_id not in reserved
                        and view.x0 < wall.x1 and view.x1 > wall.x0
                        and (view.visible_area or 0) >= Decimal('0.5')):
                    child_views.append(view)
        child_views.sort(key=lambda view: view.x0)
        children_text = ''
        if child_views:
            grouped = {}
            for child in child_views[:3]:
                subject = _nearest_subject(child, shot)
                relation = _background_relation(child, subject, context)
                grouped.setdefault(relation, []).append(
                    _the(context.labels.get(child.entity_id)))
            pieces = [f'{_join(labels)} {relation}' for relation, labels in grouped.items()]
            children_text = ', with ' + _join(pieces)
        if wall.x0 <= 25:
            where = 'runs along the left edge of the background'
        elif wall.x1 >= 75:
            where = 'closes the right side of the background'
        else:
            where = 'closes the centre background'
        clauses.append(Clause(
            f'{_none(_the(label))}{_picture_ref(context, wall.entity_id)} {where}{children_text}.',
            (wall.fact_id,), 'environment'))
    return tuple(clauses)


def _offscreen_v2(shot, scene, context):
    return _offscreen_clauses(shot, scene, context)


def _background_v2(shot, composition, context):
    scene = composition.scene
    clauses = []
    clauses.extend(_instrument_clause(shot, scene, context))
    clauses.extend(_opening_v2(shot, scene, context))
    clauses.extend(_backdrop_clauses(shot, scene, context, shot.opening))
    clauses.extend(_offscreen_v2(shot, scene, context))
    if context.scene_type != 'INTERIOR':
        clauses.extend(_free_object_clauses(shot, scene, context, set()))
        clauses.extend(Clause(text[2:], (), 'motion') for _, text in shot.lines
                       if text.startswith('- ') and ' rigid pose at ' in text)
    return tuple(clauses)


def _instrument_groups(scene, context):
    groups = {'west': [], 'centre': [], 'east': []}
    for identity, along, lateral in scene.instruments:
        label = context.labels.get(identity)
        if label is None:
            continue
        if along <= 30:
            groups['west'].append((identity, lateral))
        elif along >= 70:
            groups['east'].append((identity, lateral))
        else:
            groups['centre'].append((identity, lateral))
    return groups


def _instrument_phrase(identity, lateral, context, scene):
    label = context.labels.get(identity)
    piece = _the(label)
    inside = [child for child, parent in scene.inside
              if parent == identity and child in context.labels]
    if inside:
        piece += f' holding {_join(_the(context.labels[child]) for child in inside)}'
    return piece


def _world_v2(composition, context):
    scene = composition.scene
    clauses = []
    if context.scene_type != 'INTERIOR':
        if context.scene_type == 'SURFACE':
            clauses.append(Clause('The surface is the world plane Y=0 m.', (), 'world'))
        else:
            clauses.append(Clause('Positions use world coordinates.', (), 'world'))
        for item in scene.geometry:
            label = context.labels.get(item.entity_id)
            if label is None:
                continue
            text = f'{_none(_the(label))} measures {item.width_m} m by {item.depth_m} m'
            if item.height_m is not None:
                text += f' by {item.height_m} m'
            if item.centre is not None:
                text += f', centred at X {item.centre[0]}, Z {item.centre[1]} m'
            if item.top_m is not None:
                text += f', top Y {item.top_m} m {_height_reference(context)}'
            clauses.append(Clause(text + '.', scene.world_fact_ids, 'world'))
        return tuple(clauses)
    geometry = {item.entity_id: item for item in scene.geometry}
    sides = _wall_sides(scene)
    anchor = scene.anchor_id
    if anchor and anchor in geometry:
        item = geometry[anchor]
        label = context.labels.get(anchor, 'workstation')
        if scene.axis in ('EAST_WEST', 'WEST_EAST'):
            text = (f'{_none(_the(label))} measures {item.width_m} m east–west by '
                    f'{item.depth_m} m north–south')
        elif scene.axis in ('NORTH_SOUTH', 'SOUTH_NORTH'):
            text = (f'{_none(_the(label))} measures {item.depth_m} m north–south by '
                    f'{item.width_m} m east–west')
        else:
            text = f'{_none(_the(label))} measures {item.width_m} m by {item.depth_m} m'
        top = item.top_m if item.top_m is not None else item.height_m
        if top is not None:
            text += f', its top {top} m {_height_reference(context)}'
        if scene.axis in _AXIS_NAMES:
            text += f', its long axis running {_AXIS_NAMES[scene.axis]}'
        clauses.append(Clause(text + '.', scene.world_fact_ids, 'world'))
        groups = _instrument_groups(scene, context)
        sections = []
        for key in ('west', 'centre', 'east'):
            members = groups[key]
            if not members:
                continue
            phrases = []
            for identity, lateral in members:
                phrases.append(_instrument_phrase(identity, lateral, context, scene))
            section_label = {'west': 'its western end carries ',
                             'centre': 'its centre carries ',
                             'east': 'its eastern end carries '}[key]
            sections.append(section_label + _join(phrases))
        if sections:
            sections[0] = _none(sections[0])
            clauses.append(Clause('; '.join(sections) + '. All of them stay on this one worktop.',
                                  scene.world_fact_ids, 'world'))
        across = _transverse_relations(scene.order, scene, context)
        if across:
            clauses.append(Clause('Across the worktop, ' + _join(across) + '.',
                                  scene.world_fact_ids, 'world'))
        own_axis = _AXIS_NAMES.get(scene.axis or '')
        if own_axis:
            parallel = []
            for wall in scene.walls:
                wall_item = geometry.get(wall)
                if wall_item is None or wall_item.long_axis is None or wall not in context.pictures:
                    continue
                if set(wall_item.long_axis.replace('–', '-').split('-')) == \
                        set(own_axis.replace('–', '-').split('-')):
                    parallel.append(wall)
            if parallel:
                clauses.append(Clause(
                    f'The {_lower(label)}\'s long axis runs parallel to '
                    f'{_join(_the(_wall_name(scene, context, wall, sides)) for wall in parallel)}.',
                    scene.world_fact_ids, 'world'))
    nested_children = {child for child, parent in scene.inside}
    for wall, children in scene.wall_children:
        label = _wall_name(scene, context, wall, sides)
        if not children or wall not in context.pictures:
            continue
        direct = [child for child in children if child not in nested_children]

        def size_key(identity):
            item = geometry.get(identity)
            if item is None:
                return Decimal('0')
            return max(item.width_m or Decimal('0'), item.depth_m or Decimal('0'))
        ranked = sorted(direct, key=size_key, reverse=True)[:2]
        pieces = []
        for child in _wall_order(wall, ranked, geometry, context.labels):
            child_label = context.labels.get(child)
            if child_label is None:
                continue
            placement = _placement_text(geometry[child].placement if child in geometry else None)
            piece = _the(child_label)
            if placement:
                piece += f' {placement}'
            nested = [item for item, parent in scene.inside if parent == child and item in context.labels]
            if nested:
                piece += f', carrying {_join(_the(context.labels[item]) for item in nested)}'
            pieces.append(piece)
        if pieces:
            clauses.append(Clause(f'{_none(_the(label))}{_picture_ref(context, wall)} carries '
                                  f'{_join(pieces)}.', scene.world_fact_ids, 'world'))
    passage = next((entity for entity in context.labels
                    if context.pictures.get(entity) is not None
                    and 'passage' in context.labels[entity].lower()), None)
    if passage:
        text = (f'{_none(_the(context.labels[passage]))}{_picture_ref(context, passage)} opens into '
                f'the connected technical room')
        console = None
        for wall, children in scene.wall_children:
            for child in children:
                if 'console' in context.labels.get(child, '').lower():
                    console = (child, wall)
                    break
            if console:
                break
        if console is not None:
            text += (f', where {_the(context.labels[console[0]])} stands against '
                     f'{_the(context.labels.get(console[1], console[1]))}')
        clauses.append(Clause(text + '.', scene.world_fact_ids, 'world'))
    return tuple(clauses)
