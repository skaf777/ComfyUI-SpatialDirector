"""Controlled Language Realizer for the compact Semantic Compiler.

The realizer writes the prompt from typed facts.  It does not measure geometry,
decide visibility or parse prose.  Facts are aggregated into a small number of
thematic sentences:

* world architecture, grouped by wall side and by the support that carries the
  equipment,
* character staging, grouped by the work surface side the characters stand on,
* one shot block with camera, cast, composition and timed changes.

Every rendered fragment keeps the ids of every fact it expresses.  A fact may be
expressed directly (its own clause) or aggregated (folded into a group
sentence); the manifest records which.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import math
import re

from ..projection import CameraPose, FOV_TANGENT_SCALE, BARREL_DISTORTION
from ..text_numbers import degrees, number, percent, quantity
from .facts import Fact, FactRegistry
from .manifest import Fragment
from .ontology import Predicate
from .planner import FactPlan, readable_label

SECTION_DEFINITIONS = 'subject_definitions'
SECTION_SUMMARY = 'summary'
SECTION_RETENTION = 'retention_analysis'
SECTION_DETAIL = 'detailed_description'
SECTION_SOUND = 'overall_soundscape'
SECTION_MUSIC = 'non_diegetic_music'


class RealizationError(ValueError):
    """A mandatory fact has no legal template."""


class ClaimError(ValueError):
    """A fragment asserts a spatial claim that its facts do not support."""


# --- number and word helpers ------------------------------------------------------------------------------------

SIDE_ADJECTIVE = {'north': 'northern', 'south': 'southern', 'east': 'eastern', 'west': 'western'}
SIDE_EDGE = {'north': 'northern', 'south': 'southern', 'east': 'eastern', 'west': 'western'}
VIEW_SIDE = {'rear': 'behind', 'front': 'the front', 'anatomical left': 'their anatomical left',
             'anatomical right': 'their anatomical right', 'left': 'their left',
             'right': 'their right'}
BODY_SCREEN = {'screen-left': 'the body angled toward screen-left',
               'screen-right': 'the body angled toward screen-right',
               'away from camera': 'the body facing away from the camera',
               'toward camera': 'the body facing the camera'}
EDGE_WORD = {'left': 'left', 'right': 'right', 'top': 'top', 'bottom': 'bottom'}


def _m(value, digits=2):
    return quantity(value, digits, ' m') if value is not None else 'an unknown distance'


def _w(value):
    """A large room-scale distance: one decimal is enough."""
    if value is None:
        return 'an unknown distance'
    return quantity(value, 1, ' m') if abs(float(value)) >= 1 else quantity(value, 2, ' m')


def _p(value, digits=None):
    if value is None:
        return 'an unknown percentage'
    return percent(value, digits)


def _pct_int(fraction):
    """A screen fraction as a whole percent, keeping a near-zero value nonzero."""
    if fraction is None:
        return None
    value = float(fraction) * 100
    if value == 0:
        return '0'
    rounded = round(value)
    if rounded == 0:
        return number(value, 1)
    if rounded == 100:
        return '100'
    return str(rounded)


def _span(low, high):
    first = _pct_int(low)
    second = _pct_int(high)
    if first is None or second is None:
        return None
    if first == second and low != high:
        return f'{number(float(low) * 100, 1)}%–{number(float(high) * 100, 1)}%'
    if first == second:
        return first + '%'
    return f'{first}%–{second}%'


def _architecture_span(low, high):
    return f'{number(float(low) * 100, 1)}%–{number(float(high) * 100, 1)}%'


def _deg(value):
    return degrees(value) if value is not None else 'an unknown angle'


def _time(value):
    value = Decimal(value)
    minutes = int(value // 60)
    seconds = value - Decimal(minutes * 60)
    return f'{minutes:02d}:{seconds:06.3f}'


def _join(items):
    items = [item for item in items if item]
    if not items:
        return ''
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return items[0] + ' and ' + items[1]
    return ', '.join(items[:-1]) + ' and ' + items[-1]


def _sentence(text):
    text = text.strip()
    if not text:
        return text
    return text[0].upper() + text[1:]


def _article(word):
    return 'an' if word[:1].lower() in 'aeiou' else 'a'


def _the(text):
    if not text:
        return text
    lowered = text.lower()
    if lowered.startswith(('the ', 'a ', 'an ')):
        return text
    return 'the ' + text


def _clean(text):
    text = re.sub(r'\s+', ' ', str(text)).strip().strip('.').strip()
    return text


def _plural(count, singular, plural=None):
    return singular if count == 1 else (plural or singular + 's')


# --- templates --------------------------------------------------------------------------------------------------


def _subject_definition(p):
    line = f"<Subject {p['number']}> {p['label']}, <Picture {p['picture']}>: {p['description']}"
    if not line.endswith('.'):
        line += '.'
    if p.get('proxy_color'):
        color = str(p['proxy_color'])
        line += f' The {color} mannequin in <Video 1> represents {p["label"]}.'
    return line


def _environment_definition(p):
    refs = ', '.join(f"<Picture {item}>" for item in p['pictures'])
    text = p['description'].strip()
    if text and not text.endswith('.'):
        text += '.'
    if refs:
        return f"<Subject {p['number']}> Environment, {refs}: {text}"
    return f"<Subject {p['number']}> Environment: {text}"


def _video_reference(_p):
    if _p.get('scene_type', 'INTERIOR') != 'INTERIOR':
        return ('<Video 1> is the reference for camera, edit, framing, projected subject positions, '
                'orientations and relative scale. Use the assigned Pictures for appearance.')
    return ('<Video 1> is the reference for the camera, edit, framing, projected placement, '
            'represented body orientations and relative scale. Reproduce its successive '
            'compositions with the real character and room appearance from the corresponding '
            'Pictures. Replace the coloured mannequins with their assigned characters at the same '
            'projected positions. The Pictures provide appearance rather than alternate camera '
            'viewpoints. Perform the authored gestures, expressions and speech naturally in this '
            'layout.')


def _world_extent(p):
    count = p['wall_count']
    text = (f"The mapped area spans about {_w(p['width'])} east–west and {_w(p['depth'])} north–south, "
            f"with {p['count_word']} wall {_plural(count, 'segment')}")
    sides = []
    for name in p.get('named_sides') or ():
        picture = f" (<Picture {name['picture']}>)" if name.get('picture') else ''
        sides.append(f"the {name['side']} wall{picture}")
    if sides:
        text += '. The reference architecture is anchored by ' + _join(sides)
        if p.get('opening'):
            opening = p['opening']
            picture = f" (<Picture {opening['picture']}>)" if opening.get('picture') else ''
            text += f"; {opening['label']}{picture} is a passage"
        text += '.'
    else:
        text += '.'
    return text


def _wall_groups(p):
    parts = []
    internal = 0
    for group in p['groups']:
        picture = f" (<Picture {group['picture']}>)" if group.get('picture') else ''
        if group['side'] == 'internal':
            internal = group['count']
            continue
        count = group['count']
        if count == 1:
            parts.append(f"the {group['side']} wall{picture}")
        else:
            parts.append(f"the {group['side']} wall{picture} in {p['count_word'][count]} segments")
    if internal:
        parts.append(f"{p['count_word'][internal]} internal "
                     f"{_plural(internal, 'partition')}")
    return 'The walls are ' + _join(parts) + '.' if parts else ''


def _wall_equipment(p):
    sentences = []
    for group in p['groups']:
        if not group['items']:
            continue
        picture = f" (<Picture {group['picture']}>)" if group.get('picture') else ''
        items = list(group['items'])
        items = [_the(item) for item in items]
        if group.get('unnamed'):
            count = group['unnamed']
            items.append(f"{p['count_word'][count]} smaller {_plural(count, 'unit')}")
        sentences.append(f"Along the {group['side']} wall{picture}: {_join(items)}")
    if not sentences:
        return ''
    return '. '.join(sentences) + '.'


def _support_group(p):
    order = []
    for slot in p['slots']:
        children = []
        for child in slot['children']:
            text = child['label']
            if child.get('separated'):
                text = f"a gap, then {text}"
            if child.get('contains'):
                text += ' holding ' + _join(child['contains'])
            children.append(text)
        if children:
            order.append(f"its {slot['name']} carries {_join(children)}")
    height_ref = ('in world coordinates (Y)' if p.get('scene_type') == 'SPACE' else
                  'relative to surface Y=0' if p.get('scene_type') == 'SURFACE' else 'above the floor')
    text = (f"{_the(p['label'])} measures {_m(p['width'])} east–west by "
            f"{_m(p['depth'])} north–south, with its top {_m(p['height'])} {height_ref}")
    if p.get('long_axis'):
        text += f" and its long axis running {p['long_axis']}–{p['opposite']}"
    if order:
        text += '. ' + _sentence(_join(order))
    return _sentence(text) + '.'


def _containment(p):
    return f"{_sentence(_the(p['child']))} stands inside {_the(p['parent'])}."


def _station_group(p):
    members = list(p['members'])
    names = [member['label'] for member in members]
    side = SIDE_ADJECTIVE.get(p['side'], p['side'])
    text = (f"{_join(names)} {'stands' if len(members) == 1 else 'stand'} along the {side} "
            f"long edge of {_the(p['parent'])}")
    positions = []
    for member in members:
        if member.get('end_distance') is not None and member.get('end'):
            end = SIDE_ADJECTIVE.get(member['end'], member['end'])
            positions.append(f"{member['label']} {_w(member['end_distance'])} from its "
                             f"{end} end")
        elif member.get('fraction') is not None:
            negative = SIDE_ADJECTIVE.get(member.get('negative_end') or '', 'near')
            positions.append(f"{member['label']} {_p(member['fraction'] * 100)} of the way from "
                             f"its {negative} end")
    if positions:
        text += ', ' + _join(positions)
    edges = [member.get('edge_distance') for member in members]
    if edges and all(edge is not None for edge in edges):
        if len(members) == 1:
            text += f", {_m(edges[0])} back from the edge"
        elif len(set(str(edge) for edge in edges)) == 1:
            text += (f", {'both' if len(members) == 2 else 'all'} {_m(edges[0])} back from "
                     'the edge')
        else:
            text += ', ' + _join(f"{member['label']} {_m(member.get('edge_distance'))} back "
                                 'from the edge' for member in members)
    text += '.'
    if p.get('pair_separation') is not None:
        text += f" {_join(names)} {'stands' if len(members) == 1 else 'stand'} " \
                f"{_m(p['pair_separation'])} apart."
    bodies = [member for member in members if member.get('body')]
    if p.get('facing_mutual') and len(bodies) == len(members):
        text += (f" They face each other along {p['axis_word']}, "
                 + _join(f"{member['label']} facing {member['body']}" for member in members)
                 + '.')
    elif p.get('facing_shared') and len(bodies) == len(members):
        text += (f" {'Both' if len(members) == 2 else 'All'} face {p['facing_target']}, "
                 f"bodies turned {members[0]['body']}.")
    elif bodies:
        text += ' ' + _sentence(_join(f"{member['label']} faces {member['body']}"
                                     for member in bodies)) + '.'
    return text


def _character_pairs(p):
    sentences = []
    for pair in p['pairs']:
        text = f"{pair['first']} and {pair['second']} stand {_m(pair['distance'])} apart"
        if pair.get('left_m') is not None:
            text += f", {pair['second']} {_m(pair['left_m'])} to {pair['first']}'s anatomical {pair['side']}"
        if pair.get('forward') and pair.get('forward_m') is not None:
            text += (f" and {_m(pair['forward_m'])} {pair['forward']}"
                     if pair.get('left_m') is not None else
                     f", {pair['second']} {_m(pair['forward_m'])} {pair['forward']} of {pair['first']}")
        sentences.append(text)
    return ' '.join(_sentence(sentence.rstrip('.')) + '.' for sentence in sentences)


def _character_walls(p):
    parts = [f"{item['distance']} {item['direction']}" for item in p['directions']]
    return f"Walls around {p['label']}: " + _join(parts) + '.'


def _nearest_equipment(p):
    subjects = _join(p['subjects'])
    single = len(p['subjects']) == 1
    return (_sentence(_the(p['object'])) + f" stands closest to {subjects}, "
            f"with nearest footprint gaps of {_join(p['distances'])}.")


def _character_position(p):
    return (f"{p['label']} stands at X {number(p['x'], 2)}, Z {number(p['z'], 2)} m"
            f"{', with the body facing ' + p['body'] if p.get('body') else ''}.")


def _visibility(p):
    if p['category'] in ('V', 'P'):
        return (f"{_sentence(p['label'])} is confirmed visible; visible screen bounds are "
                'unavailable for this frame.')
    return f"{_sentence(p['label'])} is not confirmed in frame."


def _frame_scope(_p):
    return ('The following composition describes the initial frame of this shot; '
            'subsequent changes are described where available.')


def _camera(p):
    if p.get('anchor'):
        pieces = [f"beside {_the(p['anchor'])}"]
        if p.get('anchor_side'):
            pieces.append(f"on its {p['anchor_side']} side")
        if p.get('anchor_end'):
            pieces.append(f"near its {p['anchor_end']} end")
        if p.get('anchor_distance') is not None:
            pieces.append(f"{_m(p['anchor_distance'])} from it")
        height_ref = ('in world coordinates (Y)' if p.get('scene_type') == 'SPACE' else
                      'relative to surface Y=0' if p.get('scene_type') == 'SURFACE' else 'above the floor')
        text = f"The camera stands {_m(p['height'])} {height_ref} " + ', '.join(pieces)
    else:
        text = (f"The camera stands at X {number(p['x'], 2)}, Y {number(p['height'], 2)}, "
                f"Z {number(p['z'], 2)} m")
    text += f", looking {p['direction']}"
    if p.get('fov') is not None:
        text += f", with a vertical field of view of {_deg(p['fov'])}"
    text += '.'
    if p.get('axis_relation') and p.get('axis_parent'):
        mapping = {'along': 'along', 'across': 'across', 'diagonal': 'diagonally to'}
        angle = f" ({_deg(p['axis_angle'])})" if p.get('axis_angle') is not None else ''
        text += (f" The view runs {mapping.get(p['axis_relation'], p['axis_relation'])} "
                 f"{_the(p['axis_parent'])} long axis{angle}.")
    if p.get('subject'):
        view = f" from their {p['subject_side']} side" if p.get('subject_side') else ''
        text += f" It frames {p['subject']}{view}."
    return text


def _cast(p):
    count = p['count']
    text = (f"Exactly {p['count_word']} {_plural(count, 'person', 'people')} "
            f"{'is' if count == 1 else 'are'} visible.")
    for member in p['members']:
        label = member['label']
        block = f"{label} (<Subject {member['subject']}>, <Picture {member['picture']}>"
        if member.get('proxy'):
            block += f", {member['proxy']} mannequin"
        block += ')'
        sentence = block
        if member.get('station'):
            sentence += ' stands ' + member['station']
        if member.get('view'):
            sentence += ', seen ' + member['view']
        if member.get('body'):
            sentence += ', ' + member['body']
        text += ' ' + sentence + '.'
        if member.get('tiny'):
            detail = (f"only a sliver of {label} remains in frame, within {member['span_x']} "
                      f"of the frame width and {member['span_y']} of its height")
        else:
            detail = (f"{label} {'approximately occupies' if member.get('proxy_bounds') else 'occupies'} "
                      f"{member['span_x']} of the frame width and "
                      f"{member['span_y']} of its height")
            if member.get('depth') is not None:
                detail += f", about {_m(member['depth'])} in camera-space depth"
        if member.get('occluded'):
            detail += f", partly hidden by {_join(member['occluded'])}"
        if member.get('crop'):
            detail += f", running off the {_join(member['crop'])} edge" + \
                      ('s' if len(member['crop']) > 1 else '')
        text += ' ' + _sentence(detail) + '.'
    return text


def _absence(p):
    sentences = []
    if p.get('outside'):
        sentences.append(f"{_join(p['outside'])} {'stays' if len(p['outside']) == 1 else 'stay'} "
                         'outside the frame')
    if p.get('behind'):
        sentences.append(f"{_join(p['behind'])} {'is' if len(p['behind']) == 1 else 'are'} "
                         'behind the camera')
    if p.get('hidden'):
        sentences.append(f"{_join(p['hidden'])} {'is' if len(p['hidden']) == 1 else 'are'} hidden "
                         'by foreground geometry')
    if p.get('unresolved'):
        sentences.append(f"{_join(p['unresolved'])} {'is' if len(p['unresolved']) == 1 else 'are'} "
                         'not confirmed in frame')
    if not sentences:
        return ''
    return ' '.join(_sentence(sentence) + '.' for sentence in sentences)


def _composition(p):
    parts = []
    support = p.get('support')
    if support:
        label = _the(support['label'])
        span = ('is approximately visible within' if support.get('proxy_bounds') else 'is visible within')
        if support.get('area') is not None and float(support['area']) < 1.0:
            text = (f"a sliver of {label} lies within {support['span_x']} of the frame width and "
                    f"{support['span_y']} of its height")
        else:
            text = (f"{label} {span} {support['span_x']} of the frame width and "
                    f"{support['span_y']} of its height")
        if support.get('depth') is not None:
            text += f", about {_m(support['depth'])} in camera-space depth"
        if support.get('occluded'):
            text += f", partly hidden by {_join(support['occluded'])}"
        if support.get('crop'):
            text += f", running off the {_join(support['crop'])} edge" + \
                    ('s' if len(support['crop']) > 1 else '')
        parts.append(text)
    objects = [item for item in p.get('objects') or () if item]
    if objects:
        clauses = []
        for item in objects:
            clause = (f"{_the(item['label'])} "
                      f"{'is approximately visible within' if item.get('proxy_bounds') else 'is visible within'} "
                      f"{item['span_x']} of the frame width and "
                      f"{item['span_y']} of its height")
            if item.get('depth') is not None:
                clause += f", about {_m(item['depth'])} in camera-space depth"
            if item.get('occluded'):
                clause += f", partly hidden by {_join(item['occluded'])}"
            if item.get('crop'):
                clause += f", running off the {_join(item['crop'])} edge" + \
                          ('s' if len(item['crop']) > 1 else '')
            clauses.append(clause)
        parts.append('Elsewhere in the frame, ' + _join(clauses))
    slivers = [item for item in p.get('slivers') or () if item]
    if slivers:
        parts.append('; '.join(
            f"a sliver of {_the(item['label'])} within {item['span_x']} of the frame width and "
            f"{item['span_y']} of its height" for item in slivers))
    axis = p.get('axis')
    if axis:
        direction = axis.get('screen_direction')
        if axis['orientation'] == 'horizontal':
            shape = 'horizontally' + (f' toward {direction.replace("_", "-")}' if direction else '')
        elif axis['orientation'] == 'vertical':
            shape = 'vertically'
        else:
            shape = 'diagonally' + (f' toward {direction.replace("_", "-")}' if direction else '')
        depth = {'recedes': 'recedes from the camera', 'approaches': 'approaches the camera',
                 'level': 'stays at a nearly constant camera depth'}.get(
                     axis.get('depth_direction'), 'has an unresolved depth direction')
        clipped = ' and is clipped by the frame boundary' if axis.get('clipped') else ''
        parts.append(f"{_the(axis['label'])}'s top-surface long axis runs {shape} across the "
                     f"frame{clipped}, while it {depth}")
    return ' '.join(_sentence(part) + '.' for part in parts)


def _screen_order(p):
    if p.get('single'):
        return p['text']
    groups = list(p['groups'])
    pieces = []
    for index, group in enumerate(groups):
        if len(group) == 1:
            pieces.append(group[0])
        else:
            pieces.append(_join(group) + ' (their intervals overlap)')
    return ('From screen-left to screen-right: ' + ', then '.join(pieces) +
            '. No left-to-right order is asserted inside an overlapping group.')


def _screen_overlap(p):
    relation = p.get('relation')
    if relation == 'partial':
        text = (f"The screen intervals of {p['first']} and {p['second']} partially overlap; "
                'no left-to-right order is asserted between them.')
    elif relation == 'contains':
        text = (f"The screen interval of {p['first']} contains the interval of {p['second']}; "
                'no left-to-right order is asserted inside the overlap.')
    elif relation == 'contained':
        text = (f"The screen interval of {p['first']} lies within the interval of {p['second']}; "
                'no left-to-right order is asserted inside the overlap.')
    else:
        text = (f"The screen intervals of {p['first']} and {p['second']} only touch or are "
                'unresolved; their order is indeterminate.')
    return text


def _through_opening(camera, opening, bounds, depth, aspect):
    if depth.near_m is None or any(value is None for value in (
            opening.x_m, opening.y_m, opening.z_m, opening.width_m, opening.depth_m,
            opening.height_m, opening.yaw_deg)):
        return False
    x, y, z = (float(opening.x_m), float(opening.y_m), float(opening.z_m))
    yaw = math.radians(float(opening.yaw_deg))
    right = (math.cos(yaw), 0.0, -math.sin(yaw))
    normal = (math.sin(yaw), 0.0, math.cos(yaw))
    position = (float(camera.x_m), float(camera.y_m), float(camera.z_m))
    target = (float(camera.target_x_m), float(camera.target_y_m), float(camera.target_z_m))
    plane_distance = sum((position[i] - (x, y, z)[i]) * normal[i] for i in range(3))
    half_depth = float(opening.depth_m) / 2
    if abs(plane_distance) <= half_depth:
        return False
    width, height = float(opening.width_m), float(opening.height_m)
    if width <= 0 or height <= 0:
        return False
    # The contract omits the projection profile. The inverse projection depends
    # monotonically on its scale, so both permitted endpoints bound every ray.
    for scale, distortion in ((1.0, 0.0), (FOV_TANGENT_SCALE, BARREL_DISTORTION)):
        pose = CameraPose(position, target, float(camera.fov_y_deg),
                          tangent_scale=scale, distortion=distortion)
        for sx in (max(0.0, float(bounds.x_min) - 0.001),
                   min(1.0, float(bounds.x_max) + 0.001)):
            for sy in (max(0.0, float(bounds.y_min) - 0.001),
                       min(1.0, float(bounds.y_max) + 0.001)):
                u, v = 2 * sx - 1, 1 - 2 * sy
                factor = 1 + distortion * (u * u + v * v)
                ray = tuple(pose.forward[i] + pose.right[i] * u * factor * pose.tan_half * aspect
                            + pose.up[i] * v * factor * pose.tan_half for i in range(3))
                denominator = sum(ray[i] * normal[i] for i in range(3))
                if abs(denominator) < 1e-9:
                    return False
                for offset in (-half_depth, half_depth):
                    distance = (offset - plane_distance) / denominator
                    if distance <= 0 or distance >= float(depth.near_m):
                        return False
                    hit = tuple(position[i] + distance * ray[i] - (x, y, z)[i]
                                for i in range(3))
                    if abs(sum(hit[i] * right[i] for i in range(3))) > width / 2 or \
                            abs(hit[1]) > height / 2:
                        return False
    return True


def _background(p):
    parts = []
    for item in p['walls']:
        picture = f" (<Picture {item['picture']}>)" if item.get('picture') else ''
        parts.append(f"{_the(item['label'])} ({item['side']} wall){picture} at screen-{item['region']} "
                     f"within {item['span_x']} of the frame width")
    text = 'Visible architecture includes ' + _join(parts) + '.' if parts else ''
    for item in p.get('openings', []):
        picture = f" from <Picture {item['picture']}>" if item.get('picture') else ''
        text += (f" Through {_the(item['label'])}{picture}, "
                 f"{_join(item['visible'])} {'is' if len(item['visible']) == 1 else 'are'} visible.")
    return text.strip()


def _changes(p):
    sentences = []
    for move in p.get('camera') or ():
        if move.get('distance') is not None and float(move['distance']) > 0:
            sentences.append(f"From {move['start']} to {move['end']}, the camera moves "
                             f"{_m(move['distance'])} toward {move['toward'] or 'an unresolved direction'}")
        else:
            sentences.append(f"From {move['start']} to {move['end']}, the camera holds still")
        detail = move.get('detail')
        if detail and not str(detail).startswith('FOV '):
            sentences.append(f"From {move['start']} to {move['end']}, {detail}")
    for change in p.get('scale') or ():
        sentences.append(f"By {change['time']}, {change['label']}'s visible height changes from "
                         f"{change['before']} to {change['after']} of the frame")
    for event in p.get('visibility') or ():
        after = event['after']
        if after in ('OUTSIDE', 'O'):
            text = f"{event['label']} leaves the frame"
        elif after in ('OCCLUDED', 'H'):
            text = f"{event['label']} becomes fully hidden"
        elif after in ('BEHIND', 'B'):
            text = f"{event['label']} passes behind the camera"
        elif after in ('UNRESOLVED', 'U'):
            text = f"{event['label']} is no longer confirmed"
        else:
            text = f"{event['label']} enters the frame"
        if event.get('detail'):
            text += f" at the {event['detail']} edge of the frame"
        if event.get('cause') == 'camera':
            text += ' as the camera moves'
        elif event.get('cause') == 'character':
            text += f" as {event['label']} moves"
        sentences.append(f"At {event['time']}, {text}")
    for event in p.get('character') or ():
        sentences.append(f"From {event['start']} to {event['end']} {event['label']} moves "
                         f"{_m(event['distance'])} toward {event['toward'] or 'an unresolved direction'}")
    if not sentences:
        return ''
    return ' '.join(_sentence(sentence.rstrip('.')) + '.' for sentence in sentences)


def _shot_intro(p):
    if p.get('first'):
        return f"[Shot {p['number']}]"
    return f"[Shot {p['number']}] At {p['time']}, the camera cuts to a new view."


TEMPLATES = {
    'subject_definition_v1': _subject_definition,
    'environment_definition_v1': _environment_definition,
    'video_reference_v1': _video_reference,
    'world_extent_v1': _world_extent,
    'wall_groups_v1': _wall_groups,
    'wall_equipment_v1': _wall_equipment,
    'support_group_v1': _support_group,
    'containment_v1': _containment,
    'station_group_v1': _station_group,
    'character_pairs_v1': _character_pairs,
    'character_walls_v1': _character_walls,
    'nearest_equipment_v1': _nearest_equipment,
    'character_position_v1': _character_position,
    'frame_scope_v1': _frame_scope,
    'camera_v1': _camera,
    'cast_v1': _cast,
    'absence_v1': _absence,
    'visibility_v1': _visibility,
    'composition_v1': _composition,
    'screen_order_v1': _screen_order,
    'screen_overlap_v1': _screen_overlap,
    'background_v1': _background,
    'changes_v1': _changes,
    'shot_intro_v1': _shot_intro,
}


def render_template(template_id: str, parameters: dict) -> str:
    return TEMPLATES[template_id](parameters)


# --- realizer ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SpatialRealization:
    fragments: tuple[Fragment, ...]
    labels: tuple[tuple[str, str], ...]
    subject_numbers: tuple[tuple[str, int], ...]
    environment_subject: int
    environment_pictures: tuple[int, ...]
    visible_characters: tuple[str, ...]
    shots: tuple[tuple[str, Decimal, Decimal], ...]

    def label(self, identity):
        return dict(self.labels).get(identity, identity)

    def section(self, name):
        return tuple(fragment.text for fragment in self.fragments if fragment.section == name)


class Realizer:
    def __init__(self, plan: FactPlan, labels=None):
        self.plan = plan
        self.registry = plan.registry
        self.entities = self.registry.entity_map()
        self.shots = self.registry.shot_map()
        self.labels = {entity.source_id: entity.label for entity in self.registry.entities}
        if labels:
            self.labels.update({key: value for key, value in labels.items()
                                if key in self.labels})
        self.fragments: list[Fragment] = []
        self._shot_facts = {}
        self._names = {}
        self._walls = []
        self._wall_sides = {}
        self._prepare_names()

    # names ------------------------------------------------------------------------------------------------------
    def _prepare_names(self):
        self._walls = [entity for entity in self.registry.entities if entity.kind == 'wall']
        self._wall_sides = self._classify_walls()
        used = set()
        unnamed = 0
        for entity in sorted(self.registry.entities, key=lambda item: (item.z_m or 0,
                                                                       item.x_m or 0,
                                                                       item.source_id)):
            if entity.is_character:
                label = _clean(entity.label)
                if readable_label(label):
                    self._names[entity.source_id] = label
                else:
                    self._names[entity.source_id] = f'Character {len(self._names) + 1}'
                continue
            label = _clean(entity.label)
            if entity.kind == 'wall':
                self._names[entity.source_id] = self._wall_name(entity)
                continue
            if readable_label(label):
                self._names[entity.source_id] = label
                continue
            if entity.kind == 'placeholder':
                self._names[entity.source_id] = 'passage marker'
                continue
            unnamed += 1
            self._names[entity.source_id] = f'equipment unit {unnamed}'
            used.add(entity.source_id)
        self._unnamed = used

    def _classify_walls(self):
        walls = self._walls
        if not walls:
            return {}
        left, right, near, far = self._room_bounds()
        sides = {}
        for entity in walls:
            x, z = float(entity.x_m), float(entity.z_m)
            candidates = (('west', abs(x - left)), ('east', abs(x - right)),
                          ('north', abs(z - near)), ('south', abs(z - far)))
            side, distance = min(candidates, key=lambda item: item[1])
            sides[entity.source_id] = side if distance <= 0.5 else 'internal'
        return sides

    def _room_bounds(self):
        left = right = near = far = None
        for entity in self._walls:
            yaw = math.radians(float(entity.yaw_deg or 0))
            width, depth = float(entity.width_m), float(entity.depth_m)
            half_x = (abs(width * math.cos(yaw)) + abs(depth * math.sin(yaw))) / 2
            half_z = (abs(width * math.sin(yaw)) + abs(depth * math.cos(yaw))) / 2
            x, z = float(entity.x_m), float(entity.z_m)
            left = x - half_x if left is None else min(left, x - half_x)
            right = x + half_x if right is None else max(right, x + half_x)
            near = z - half_z if near is None else min(near, z - half_z)
            far = z + half_z if far is None else max(far, z + half_z)
        return left, right, near, far

    def _wall_name(self, entity):
        side = self._wall_sides.get(entity.source_id, 'internal')
        if side == 'internal':
            return 'an internal wall'
        return f'the {side} wall'

    def _wall_picture(self, entity):
        fact = self.one(Predicate.REFERENCE, entity.source_id, include_supporting=True)
        return fact.typed_value().picture if fact is not None else entity.picture

    def name(self, identity):
        label = self._names.get(identity, _clean(self.labels.get(identity, identity)))
        entity = self.entities.get(identity)
        if entity is not None and not entity.is_character and len(label) > 1:
            if label[0].isupper() and label[1].islower():
                label = label[0].lower() + label[1:]
        return label

    def the(self, identity):
        return _the(self.name(identity))

    def _subject(self, identity):
        return self.name(identity)

    def facts(self, predicate, subject=None, shot=None, include_supporting=False):
        source = self.plan.selected
        if include_supporting:
            source = source + self.plan.supporting
        return tuple(fact for fact in source
                     if fact.predicate == predicate
                     and (subject is None or fact.subject_id == subject)
                     and (shot is None or fact.shot_id == shot))

    def one(self, predicate, subject, shot=None, include_supporting=False):
        matches = self.facts(predicate, subject, shot, include_supporting)
        return matches[0] if matches else None

    def _ids(self, *facts):
        return tuple(fact.fact_id for fact in facts if fact is not None)

    def emit(self, section, template_id, fact_ids, parameters, protected=True,
             direct_fact_ids=()):
        if self.registry.scene_type != 'INTERIOR' and template_id in ('camera_v1', 'support_group_v1'):
            parameters = dict(parameters, scene_type=self.registry.scene_type)
        text = render_template(template_id, parameters)
        number = len(self.fragments) + 1
        direct = tuple(dict.fromkeys(direct_fact_ids))
        self.fragments.append(Fragment(
            fragment_id=f'frag_{number:04d}', section=section, text=text,
            fact_ids=tuple(dict.fromkeys(fact_ids)), template_id=template_id,
            protected=protected, parameters=parameters, direct_fact_ids=direct))
        return self.fragments[-1]

    def _num(self, value):
        return None if value is None else float(value)

    # world ------------------------------------------------------------------------------------------------------
    def _world(self):
        self._world_extent()
        self._wall_groups()
        self._wall_equipment()
        self._supports()
        self._staging()

    def _wall_entities(self):
        return self._walls

    def _world_extent(self):
        walls = self._walls
        if not walls:
            return
        left, right, near, far = self._room_bounds()
        width, depth = right - left, far - near
        named_sides, seen = [], set()
        for entity in sorted(walls, key=lambda item: item.source_id):
            side = self._wall_sides.get(entity.source_id)
            picture = self._wall_picture(entity)
            if side in (None, 'internal') or side in seen or picture is None:
                continue
            seen.add(side)
            named_sides.append({'side': side, 'picture': picture})
        opening = None
        for entity in self.registry.entities:
            if entity.kind != 'placeholder':
                continue
            side = self._wall_sides.get(entity.source_id)
            if side is None:
                side = self._side_of(entity, left, right, near, far)
            opening = {'label': self.the(entity.source_id), 'side': side,
                       'picture': entity.picture}
            break
        identity = [self.one(Predicate.IDENTITY, entity.source_id) for entity in walls]
        orientation = [self.one(Predicate.ORIENTATION, entity.source_id) for entity in walls]
        reference = [self.one(Predicate.REFERENCE, entity.source_id) for entity in walls]
        self.emit(SECTION_DEFINITIONS, 'world_extent_v1',
                  self._ids(*identity, *orientation, *reference),
                  {'width': width, 'depth': depth, 'wall_count': len(walls),
                   'count_word': self._count_word(len(walls)),
                   'named_sides': named_sides, 'opening': opening})

    def _side_of(self, entity, left, right, near, far):
        x, z = float(entity.x_m), float(entity.z_m)
        candidates = (('west', abs(x - left)), ('east', abs(x - right)),
                      ('north', abs(z - near)), ('south', abs(z - far)))
        side, distance = min(candidates, key=lambda item: item[1])
        return side if distance <= 0.5 else 'internal'

    def _wall_groups(self):
        groups: dict[str, list] = {}
        for entity in self._walls:
            groups.setdefault(self._wall_sides.get(entity.source_id, 'internal'), []).append(entity)
        rows, ids = [], []
        for side in ('north', 'south', 'east', 'west', 'internal'):
            if not groups.get(side):
                continue
            entities = groups[side]
            longest = max(float(entity.width_m) if float(entity.width_m) >= float(entity.depth_m)
                          else float(entity.depth_m) for entity in entities)
            picture = next((self._wall_picture(entity) for entity in sorted(
                entities, key=lambda item: item.source_id)
                if self._wall_picture(entity) is not None), None)
            rows.append({'side': side, 'count': len(entities), 'longest_m': longest,
                         'picture': picture})
            for entity in entities:
                ids.extend(self._ids(self.one(Predicate.POSITION, entity.source_id),
                                     self.one(Predicate.ORIENTATION, entity.source_id),
                                     self.one(Predicate.REFERENCE, entity.source_id)))
        if rows:
            self.emit(SECTION_DEFINITIONS, 'wall_groups_v1', tuple(ids),
                      {'groups': rows,
                       'count_word': {count: self._count_word(count)
                                      for count in range(1, len(self._walls) + 1)}})

    def _wall_equipment(self):
        groups: dict[str, dict] = {}
        ids = []
        for fact in self.facts(Predicate.RELATIVE_POSITION, include_supporting=True):
            value = fact.typed_value()
            if value.relation != 'near_wall' or not value.parent_id:
                continue
            wall = value.parent_id
            entity = self.entities.get(fact.subject_id)
            if entity is None or entity.kind == 'wall':
                continue
            side = self._wall_sides.get(wall, 'internal')
            group = groups.setdefault(side, {'side': side, 'picture': self._wall_picture(
                entity=self.entities[wall]) if wall in self.entities else None,
                'items': [], 'unnamed': 0})
            distance = self.one(Predicate.DISTANCE, fact.subject_id, include_supporting=True)
            if fact.subject_id in self._unnamed:
                group['unnamed'] += 1
            else:
                name = self.name(fact.subject_id)
                group['items'].append(name)
                ids.extend(self._ids(fact, distance, self.one(Predicate.IDENTITY,
                                                              fact.subject_id)))
        rows = []
        for side in ('north', 'south', 'east', 'west', 'internal'):
            if side not in groups:
                continue
            group = groups[side]
            group['items'] = sorted(group['items'])
            rows.append(group)
        if rows:
            self.emit(SECTION_DEFINITIONS, 'wall_equipment_v1', tuple(ids),
                      {'groups': rows,
                       'count_word': {count: self._count_word(count)
                                      for count in range(1, len(self.registry.entities) + 1)}})

    def _primary_support_ids(self):
        if not hasattr(self, '_support_ids'):
            ids = []
            seen = set()
            for fact in self.facts(Predicate.RELATIVE_POSITION):
                value = fact.typed_value()
                if value.relation == 'station' and value.parent_id and value.parent_id not in seen:
                    seen.add(value.parent_id)
                    ids.append(value.parent_id)
            self._support_ids = ids
        return self._support_ids

    def _supports(self):
        used_containment = set()
        for parent in self._primary_support_ids():
            parent_entity = self.entities.get(parent)
            position = self.one(Predicate.POSITION, parent)
            alignment = self.one(Predicate.ORIENTATION, parent)
            if parent_entity is None or position is None:
                continue
            value = position.typed_value()
            axis = (alignment.typed_value().body_direction if alignment is not None else None)
            if axis in ('east', 'west'):
                axis_text = 'east–west'
                negative, positive = 'west', 'east'
            elif axis in ('north', 'south'):
                axis_text = 'north–south'
                negative, positive = 'south', 'north'
            else:
                axis_text = None
                negative, positive = 'near', 'far'
            span = float(value.width_m) if negative in ('west', 'east') else float(value.depth_m)
            along_x = negative in ('west', 'east')
            origin = float(value.x_m) if along_x else float(value.z_m)
            low = origin - span / 2
            children = []
            ids = []
            for fact in self.facts(Predicate.SUPPORT):
                support = fact.typed_value()
                if support.parent_id != parent:
                    continue
                child_entity = self.entities.get(fact.subject_id)
                if child_entity is None:
                    continue
                child_position = self.one(Predicate.POSITION, fact.subject_id,
                                          include_supporting=True)
                if child_position is None:
                    continue
                child_value = child_position.typed_value()
                coordinate = float(child_value.x_m) if along_x else float(child_value.z_m)
                fraction = (coordinate - low) / span if span else 0.5
                if fraction < 0.34:
                    slot = f"{SIDE_ADJECTIVE.get(negative, negative)} end"
                elif fraction > 0.66:
                    slot = f"{SIDE_ADJECTIVE.get(positive, positive)} end"
                else:
                    slot = 'centre'
                contains = []
                for containment_fact in self.facts(Predicate.CONTAINMENT,
                                                   include_supporting=True):
                    containment = containment_fact.typed_value()
                    if containment.parent_id == fact.subject_id:
                        if containment_fact.subject_id in self._unnamed:
                            continue
                        contains.append(self.the(containment_fact.subject_id))
                        used_containment.add(containment_fact.fact_id)
                        ids.extend(self._ids(containment_fact,
                                             self.one(Predicate.IDENTITY,
                                                      containment_fact.subject_id,
                                                      include_supporting=True)))
                children.append({'label': self.the(fact.subject_id), 'slot': slot,
                                 'contains': contains, 'separated': False})
                ids.extend(self._ids(fact,
                                     self.one(Predicate.IDENTITY, fact.subject_id,
                                              include_supporting=True),
                                     self.one(Predicate.ORIENTATION, fact.subject_id,
                                              include_supporting=True),
                                     child_position))
            if not children:
                continue
            order = [f"{SIDE_ADJECTIVE.get(negative, negative)} end", 'centre',
                     f"{SIDE_ADJECTIVE.get(positive, positive)} end"]
            slots = []
            for name in order:
                members = [child for child in children if child['slot'] == name]
                if members:
                    slots.append({'name': name, 'children': members})
            self.emit(SECTION_DEFINITIONS, 'support_group_v1',
                      self._ids(position, alignment, self.one(Predicate.IDENTITY, parent)) + tuple(ids),
                      {'label': self.name(parent), 'width': self._num(value.width_m),
                       'depth': self._num(value.depth_m), 'height': self._num(value.height_m),
                       'long_axis': axis_text.split('–')[0] if axis_text else None,
                       'opposite': (axis_text.split('–')[1] if axis_text else None),
                       'slots': slots})
        # A containment whose parent is not already part of a support sentence.
        for fact in self.facts(Predicate.CONTAINMENT, include_supporting=True):
            value = fact.typed_value()
            if fact.fact_id in used_containment:
                continue
            if value.parent_id in self._primary_support_ids():
                continue
            if value.parent_id == 'camera' or self.entities.get(value.parent_id) is None:
                continue
            if fact.subject_id in self._unnamed or value.parent_id in self._unnamed:
                continue
            self.emit(SECTION_DEFINITIONS, 'containment_v1', (fact.fact_id,),
                      {'child': self.name(fact.subject_id),
                       'parent': self.name(value.parent_id)})

    def _staging(self):
        groups: dict[tuple[str, str], list] = {}
        station_facts = {}
        for fact in self.facts(Predicate.RELATIVE_POSITION):
            value = fact.typed_value()
            if value.relation != 'station' or not value.parent_id:
                continue
            key = (value.parent_id, value.side_world or 'near')
            groups.setdefault(key, []).append(fact)
            station_facts[fact.subject_id] = fact
        nearest = {}
        for fact in self.facts(Predicate.RELATIVE_POSITION):
            value = fact.typed_value()
            if value.relation == 'nearest_character' and value.parent_id:
                nearest[fact.subject_id] = fact
        for (parent, side), facts in sorted(groups.items()):
            members = []
            ids = []
            for fact in sorted(facts, key=lambda item: (
                    item.typed_value().along_fraction
                    if item.typed_value().along_fraction is not None else Decimal('0'),
                    self.name(item.subject_id))):
                value = fact.typed_value()
                orientation = self.one(Predicate.ORIENTATION, fact.subject_id)
                edge = next((item for item in self.facts(Predicate.DISTANCE, fact.subject_id)
                             if item.typed_value().measurement == 'base_point_to_footprint'), None)
                body = orientation.typed_value().body_direction if orientation is not None else None
                members.append({
                    'label': self.name(fact.subject_id),
                    'end': value.end,
                    'end_distance': self._num(value.distance_to_end_m),
                    'fraction': self._num(value.along_fraction),
                    'negative_end': value.negative_end,
                    'edge_distance': self._num(edge.typed_value().distance_m) if edge else None,
                    'body': body,
                    'facing': value.parent_id,
                    'facing_relation': orientation.typed_value().relation
                    if orientation is not None else None,
                    'separated': orientation.typed_value().separated
                    if orientation is not None else None})
                ids.extend(self._ids(fact, edge, orientation,
                                     self.one(Predicate.IDENTITY, fact.subject_id),
                                     self.one(Predicate.REFERENCE, fact.subject_id),
                                     self.one(Predicate.POSITION, fact.subject_id)))
            pair_distance = None
            facing_mutual = False
            facing_shared = False
            if len(members) == 2 and all(member['facing'] for member in members):
                first, second = members
                facing_mutual = (first['facing_relation'] == 'along'
                                 and first['separated'] is False
                                 and second['facing_relation'] == 'along'
                                 and second['separated'] is False)
                facing_shared = all(member['facing_relation'] == 'worktop'
                                    for member in members) and len(
                    {member['body'] for member in members}) == 1
            else:
                facing_shared = all(member['facing_relation'] == 'worktop' for member in members) \
                    and len({member['body'] for member in members}) == 1
            self.emit(SECTION_DEFINITIONS, 'station_group_v1', tuple(ids), {
                'parent': self.name(parent), 'side': side, 'members': members,
                'pair_separation': pair_distance,
                'facing_mutual': facing_mutual, 'facing_shared': facing_shared,
                'facing_target': _the(self.name(parent)),
                'axis_word': 'the worktop'})

        wall_done = set()
        object_done = set()
        self._character_pairs()
        for fact in self.facts(Predicate.RELATIVE_POSITION):
            value = fact.typed_value()
            if value.relation == 'wall_relation' and value.parent_id:
                if fact.subject_id in wall_done:
                    continue
                wall_done.add(fact.subject_id)
                self._character_walls(fact)
            elif value.relation == 'nearest_object' and value.parent_id:
                if value.parent_id in object_done:
                    continue
                object_done.add(value.parent_id)
                self._nearest_object(fact)

        for entity in self.registry.entities:
            if not entity.is_character or entity.source_id in station_facts:
                continue
            position = self.one(Predicate.POSITION, entity.source_id)
            orientation = self.one(Predicate.ORIENTATION, entity.source_id)
            if position is None:
                continue
            value = position.typed_value()
            self.emit(SECTION_DEFINITIONS, 'character_position_v1',
                      self._ids(position, orientation, self.one(Predicate.IDENTITY,
                                                               entity.source_id)),
                      {'label': self.name(entity.source_id), 'x': self._num(value.x_m),
                       'z': self._num(value.z_m),
                       'body': orientation.typed_value().body_direction
                       if orientation is not None else None})

    def _character_pairs(self):
        relations = [fact for fact in self.facts(Predicate.RELATIVE_POSITION)
                     if fact.typed_value().relation == 'nearest_character'
                     and fact.typed_value().parent_id]
        distances = [fact for fact in self.facts(Predicate.DISTANCE)
                     if fact.typed_value().measurement == 'centre_to_centre']
        pairs: dict[frozenset, dict] = {}
        for fact in relations:
            key = frozenset((fact.subject_id, fact.typed_value().parent_id))
            pairs.setdefault(key, {})['relation'] = fact
        for fact in distances:
            key = frozenset((fact.subject_id, fact.object_id))
            if any(self.entities.get(item) is not None and self.entities[item].is_character
                   for item in key):
                pairs.setdefault(key, {}).setdefault('distances', []).append(fact)
        rows = []
        ids = []
        for key, entry in sorted(pairs.items(), key=lambda item: sorted(item[0])):
            if len(key) != 2:
                continue
            first, second = sorted(key, key=lambda item: self.name(item))
            distance = (entry.get('distances') or [None])[0]
            if distance is None:
                continue
            relation = entry.get('relation')
            row = {'first': self.name(first), 'second': self.name(second),
                   'distance': self._num(distance.typed_value().distance_m),
                   'left_m': None, 'side': None, 'forward': None, 'forward_m': None}
            ids.extend(item.fact_id for item in entry.get('distances') or ())
            if relation is not None:
                value = relation.typed_value()
                subject = relation.subject_id
                parent = value.parent_id
                other = second if subject == first else first
                row['first'], row['second'] = self.name(subject), self.name(other)
                if value.local_left_m is not None and value.local_side in ('left', 'right'):
                    row['left_m'] = self._num(abs(value.local_left_m))
                    row['side'] = value.local_side
                if value.local_forward_m is not None and value.local_forward in ('ahead', 'behind'):
                    row['forward'] = value.local_forward
                    row['forward_m'] = self._num(abs(value.local_forward_m))
                ids.append(relation.fact_id)
            rows.append(row)
        if rows:
            self.emit(SECTION_DEFINITIONS, 'character_pairs_v1', tuple(ids),
                      {'pairs': rows})

    def _character_walls(self, fact):
        value = fact.typed_value()
        entity = self.entities.get(fact.subject_id)
        if entity is None or not entity.is_character:
            return
        rows = []
        ids = [fact.fact_id]
        for item in self.facts(Predicate.RELATIVE_POSITION, fact.subject_id):
            candidate = item.typed_value()
            if candidate.relation != 'wall_relation' or not candidate.parent_id:
                continue
            direction = {'ahead': 'ahead', 'behind': 'behind',
                         'anatomical_left': 'to the left', 'anatomical_right': 'to the right'
                         }.get(candidate.vertical_relation, candidate.vertical_relation)
            rows.append({'direction': direction, 'distance': _w(candidate.distance_to_end_m)})
            ids.append(item.fact_id)
        order = {'ahead': 0, 'behind': 1, 'to the left': 2, 'to the right': 3}
        rows.sort(key=lambda item: order.get(item['direction'], 9))
        if rows:
            self.emit(SECTION_DEFINITIONS, 'character_walls_v1', tuple(ids),
                      {'label': self.name(fact.subject_id), 'directions': rows})

    def _nearest_object(self, fact):
        value = fact.typed_value()
        first = fact.subject_id
        distance = next((item for item in self.facts(Predicate.DISTANCE, first)
                         if item.typed_value().measurement == 'nearest_object_gap'
                         and item.object_id == value.parent_id), None)
        if distance is None:
            return
        peers = [first] + [item.subject_id for item in self.facts(Predicate.RELATIVE_POSITION)
                           if item.typed_value().relation == 'nearest_object'
                           and item.typed_value().parent_id == value.parent_id
                           and item.subject_id != first]
        peers.sort(key=lambda item: (self.entities[item].z_m
                                     if item in self.entities and self.entities[item].z_m is not None
                                     else Decimal('0'),
                                     self.name(item)))
        subjects = [self.name(item) for item in peers]
        distances = []
        ids = [fact.fact_id, distance.fact_id]
        for item in peers:
            found = next((entry for entry in self.facts(Predicate.DISTANCE, item)
                          if entry.typed_value().measurement == 'nearest_object_gap'
                          and entry.object_id == value.parent_id), None)
            distances.append(_m(found.typed_value().distance_m) if found else 'an unknown distance')
            if found is not None:
                ids.append(found.fact_id)
            relation = next((entry for entry in self.facts(Predicate.RELATIVE_POSITION, item)
                             if entry.typed_value().relation == 'nearest_object'
                             and entry.typed_value().parent_id == value.parent_id), None)
            if relation is not None:
                ids.append(relation.fact_id)
        self.emit(SECTION_DEFINITIONS, 'nearest_equipment_v1', tuple(ids),
                  {'object': self.name(value.parent_id), 'subjects': subjects,
                   'distances': distances})

    # shots -----------------------------------------------------------------------------------------------------
    def _occluder_names(self, ids):
        names = [self.name(item) for item in ids if item not in self._unnamed]
        return names[:2] or ['foreground equipment']

    def _camera(self, shot_id):
        fact = self.one(Predicate.CAMERA, 'camera', shot_id)
        if fact is None:
            return
        value = fact.typed_value()
        anchor = self.name(value.anchor_id) if value.anchor_id else None
        subject = self.name(value.subject_id) if value.subject_id else None
        self.emit(SECTION_DETAIL, 'camera_v1', (fact.fact_id,),
                  {'anchor': anchor, 'anchor_side': value.anchor_side,
                   'anchor_end': value.anchor_end, 'above_top': self._num(value.above_top_m),
                   'x': self._num(value.x_m), 'y': self._num(value.y_m),
                   'z': self._num(value.z_m), 'height': self._num(value.y_m),
                   'anchor_distance': self._num(value.anchor_distance_m),
                   'direction': value.direction_world, 'fov': self._num(value.fov_y_deg),
                   'subject': subject, 'subject_side': value.subject_side,
                   'axis_relation': value.axis_relation,
                   'axis_angle': self._num(value.axis_angle_deg),
                   'axis_parent': self.name(value.anchor_id) if value.anchor_id else None},
                  direct_fact_ids=(fact.fact_id,))

    def _shot_intro(self, shot_id, index):
        shot = self.shots[shot_id]
        camera = self.one(Predicate.CAMERA, 'camera', shot_id)
        self.emit(SECTION_DETAIL, 'shot_intro_v1',
                  (camera.fact_id,) if camera else (),
                  {'number': index + 1, 'first': index == 0, 'time': _time(shot.start_s)},
                  protected=bool(camera),
                  direct_fact_ids=(camera.fact_id,) if camera else ())

    def _station_phrase(self, identity):
        fact = next((item for item in self.facts(Predicate.RELATIVE_POSITION, identity)
                     if item.typed_value().relation == 'station'), None)
        if fact is None:
            return None
        value = fact.typed_value()
        side = SIDE_EDGE.get(value.side_world or '', value.side_world or '')
        if value.end:
            return (f"at the {value.end} end of {self.the(value.parent_id)}'s "
                    f"{side} side" if side else
                    f"at the {value.end} end of {self.the(value.parent_id)}")
        return f"along the {side} side of {self.the(value.parent_id)}" if side else \
            f"beside {self.the(value.parent_id)}"

    def _cast(self, shot_id):
        bounds = [fact for fact in self.facts(Predicate.SCREEN_BOUNDS, shot=shot_id)
                  if self.entities.get(fact.subject_id) is not None
                  and self.entities[fact.subject_id].is_character]
        bounds.sort(key=lambda fact: (fact.typed_value().x_min, fact.subject_id))
        if not bounds:
            return
        visibility = {}
        for fact in self.facts(Predicate.VISIBILITY, shot=shot_id):
            if self.entities.get(fact.subject_id) is not None and \
                    self.entities[fact.subject_id].is_character:
                visibility[fact.subject_id] = fact
        members, ids = [], []
        done = set()
        for fact in bounds:
            subject = fact.subject_id
            if subject in done:
                continue
            done.add(subject)
            value = fact.typed_value()
            area_fact = self.one(Predicate.SCREEN_AREA, subject, shot_id)
            view = self.one(Predicate.CAMERA_VIEW, subject, shot_id)
            depth = self.one(Predicate.DEPTH, subject, shot_id)
            occl = self.one(Predicate.OCCLUSION, subject, shot_id)
            crop = self.one(Predicate.CROP, subject, shot_id)
            identity = self.one(Predicate.IDENTITY, subject)
            reference = self.one(Predicate.REFERENCE, subject)
            area = float(area_fact.typed_value().visible_area_pct) if area_fact else 0.0
            member = {
                'label': self.name(subject),
                'subject': self.subject_numbers().get(subject, 1),
                'picture': self.entities[subject].picture,
                'proxy': reference.typed_value().proxy_color if reference is not None else None,
                'station': self._station_phrase(subject),
                'view': None, 'body': None,
                'span_x': _span(value.x_min, value.x_max),
                'span_y': _span(value.y_min, value.y_max),
                'proxy_bounds': value.bounds_type.startswith('approximate')
                or 'proxy' in value.bounds_type,
                'depth': self._num(depth.typed_value().centre_m) if depth else None,
                'tiny': area < 0.1 or (crop is not None and float(value.x_max - value.x_min) < 0.05),
                'occluded': None, 'visible_fraction': None, 'crop': None}
            if view is not None:
                view_value = view.typed_value()
                side = VIEW_SIDE.get(view_value.camera_side, view_value.camera_side)
                member['view'] = f"from {side} in a {view_value.view_type} view"
                member['body'] = BODY_SCREEN.get(view_value.body_screen_direction)
                if member['body'] is None and view_value.body_screen_direction:
                    member['body'] = f"the body facing {view_value.body_screen_direction}"
            if occl is not None:
                occl_value = occl.typed_value()
                member['occluded'] = self._occluder_names(occl_value.occluder_ids)
                member['visible_fraction'] = self._num(occl_value.visible_fraction_pct)
            if crop is not None:
                member['crop'] = list(crop.typed_value().edges)
            members.append(member)
            ids.extend(self._ids(fact, area_fact, view, depth, occl, crop, identity, reference,
                                 visibility.get(subject)))
        self.emit(SECTION_DETAIL, 'cast_v1', tuple(ids),
                  {'count': len(members), 'count_word': self._count_word(len(members)),
                   'members': members})

    def _count_word(self, count):
        words = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven',
                 8: 'eight', 9: 'nine', 10: 'ten'}
        return words.get(count, str(count))

    def _absence(self, shot_id):
        groups = {'outside': [], 'behind': [], 'hidden': [], 'unresolved': []}
        ids = []
        for fact in self.facts(Predicate.VISIBILITY, shot=shot_id):
            subject = fact.subject_id
            entity = self.entities.get(subject)
            if entity is None or not entity.is_character:
                continue
            category = fact.typed_value().category
            if category in ('V', 'P'):
                if self.one(Predicate.SCREEN_BOUNDS, subject, shot_id) is None:
                    self.emit(SECTION_DETAIL, 'visibility_v1', (fact.fact_id,),
                              {'label': self.name(subject), 'category': category,
                               'no_bounds': True}, direct_fact_ids=(fact.fact_id,))
                continue
            if category == 'N':
                continue
            key = {'O': 'outside', 'B': 'behind', 'H': 'hidden', 'E': 'outside',
                   'U': 'unresolved'}.get(category)
            if key is None:
                continue
            groups[key].append(self.name(subject))
            ids.append(fact.fact_id)
        if not ids:
            return
        self.emit(SECTION_DETAIL, 'absence_v1', tuple(ids), groups,
                  direct_fact_ids=tuple(ids))

    def _composition(self, shot_id):
        bounds = self.facts(Predicate.SCREEN_BOUNDS, shot=shot_id, include_supporting=True)
        support_id = None
        for fact in bounds:
            if fact.subject_id in self._primary_support_ids():
                support_id = fact.subject_id
                break
        support = None
        ids = []
        if support_id is not None:
            fact = self.one(Predicate.SCREEN_BOUNDS, support_id, shot_id)
            value = fact.typed_value()
            depth = self.one(Predicate.DEPTH, support_id, shot_id)
            occl = self.one(Predicate.OCCLUSION, support_id, shot_id)
            crop = self.one(Predicate.CROP, support_id, shot_id)
            visibility = self.one(Predicate.VISIBILITY, support_id, shot_id)
            area_fact = self.one(Predicate.SCREEN_AREA, support_id, shot_id)
            support = {'label': self.name(support_id),
                       'span_x': _span(value.x_min, value.x_max),
                       'span_y': _span(value.y_min, value.y_max),
                       'proxy_bounds': value.bounds_type.startswith('approximate')
                       or 'proxy' in value.bounds_type,
                       'area': self._num(area_fact.typed_value().visible_area_pct)
                       if area_fact is not None else None,
                       'depth': self._num(depth.typed_value().centre_m) if depth else None,
                       'occluded': self._occluder_names(occl.typed_value().occluder_ids)
                       if occl is not None and
                       occl.typed_value().relation == 'partly_occluded' else None,
                       'crop': list(crop.typed_value().edges) if crop is not None else None}
            ids.extend(self._ids(fact, depth, occl, crop, visibility, area_fact,
                                 self.one(Predicate.IDENTITY, support_id)))
        objects = []
        slivers = []
        candidates = []
        supported = {fact.subject_id for fact in self.registry.facts
                     if fact.predicate == Predicate.SUPPORT
                     and fact.typed_value().parent_id in self._primary_support_ids()}
        supported |= {fact.subject_id for fact in self.registry.facts
                      if fact.predicate == Predicate.CONTAINMENT
                      and fact.typed_value().parent_id in supported}
        visible_walls = {fact.subject_id for fact in bounds
                         if self.entities.get(fact.subject_id) is not None
                         and self.entities[fact.subject_id].kind == 'wall'}
        supported |= {fact.subject_id for fact in self.registry.facts
                      if fact.predicate == Predicate.RELATIVE_POSITION
                      and fact.typed_value().relation == 'near_wall'
                      and fact.typed_value().parent_id in visible_walls
                      and any(depth.subject_id == fact.subject_id and depth.shot_id == shot_id
                              and depth.predicate == Predicate.DEPTH
                              and depth.typed_value().band == 'background'
                              for depth in self.registry.facts)}
        for fact in bounds:
            subject = fact.subject_id
            if subject == support_id or (subject not in supported and
                    subject not in self.plan.primary.get(shot_id, frozenset())):
                continue
            entity = self.entities.get(subject)
            if entity is None or entity.is_character or entity.kind == 'wall':
                continue
            if subject in self._unnamed:
                continue
            area_fact = self.one(Predicate.SCREEN_AREA, subject, shot_id, include_supporting=True)
            area = float(area_fact.typed_value().visible_area_pct) if area_fact else 0.0
            candidates.append((area, fact, area_fact))
        candidates.sort(key=lambda item: (-item[0], item[1].subject_id))
        # A small but named object still enters the frame as a sliver.
        sliver_pool = []
        for fact in bounds:
            subject = fact.subject_id
            if subject == support_id or subject in self._unnamed:
                continue
            entity = self.entities.get(subject)
            if entity is None or entity.is_character or entity.kind == 'wall':
                continue
            area_fact = self.one(Predicate.SCREEN_AREA, subject, shot_id,
                                 include_supporting=True)
            area = float(area_fact.typed_value().visible_area_pct) if area_fact else 0.0
            if 0 < area < 0.8:
                sliver_pool.append((area, fact, area_fact))
        sliver_pool.sort(key=lambda item: (-item[0], item[1].subject_id))
        sliver_pool = [item for index, item in enumerate(sliver_pool)
                       if index < 2 or item[1].subject_id in supported]
        for area, fact, area_fact in candidates:
            if area <= 0:
                continue
            if area < 0.8:
                continue
            value = fact.typed_value()
            depth = self.one(Predicate.DEPTH, fact.subject_id, shot_id)
            occl = self.one(Predicate.OCCLUSION, fact.subject_id, shot_id)
            crop = self.one(Predicate.CROP, fact.subject_id, shot_id)
            objects.append({'label': self.name(fact.subject_id),
                            'span_x': _span(value.x_min, value.x_max),
                            'span_y': _span(value.y_min, value.y_max),
                            'proxy_bounds': value.bounds_type.startswith('approximate')
                            or 'proxy' in value.bounds_type,
                            'depth': self._num(depth.typed_value().centre_m) if depth else None,
                            'occluded': self._occluder_names(occl.typed_value().occluder_ids)
                            if occl is not None and
                            occl.typed_value().relation == 'partly_occluded' else None,
                            'crop': list(crop.typed_value().edges) if crop is not None else None})
            ids.extend(self._ids(fact, area_fact, depth, occl, crop,
                                 self.one(Predicate.VISIBILITY, fact.subject_id, shot_id),
                                 self.one(Predicate.IDENTITY, fact.subject_id)))
        for area, fact, area_fact in sliver_pool:
            value = fact.typed_value()
            slivers.append({'label': self.name(fact.subject_id),
                            'span_x': _span(value.x_min, value.x_max),
                            'span_y': _span(value.y_min, value.y_max)})
            ids.extend(self._ids(fact, area_fact,
                                 self.one(Predicate.IDENTITY, fact.subject_id),
                                 self.one(Predicate.VISIBILITY, fact.subject_id, shot_id)))
        axis = None
        rendered = {support_id} | {item['label'] for item in objects}
        axis_fact = next((fact for fact in self.facts(Predicate.SCREEN_AXIS, shot=shot_id)
                          if self.plan.role(fact.fact_id).value == 'compositional'
                          and (fact.subject_id == support_id
                               or self.name(fact.subject_id) in rendered)), None)
        if axis_fact is not None:
            value = axis_fact.typed_value()
            if not value.entirely_off_frame:
                axis = {'label': self.name(axis_fact.subject_id),
                        'orientation': value.orientation,
                        'screen_direction': value.screen_direction,
                        'depth_direction': value.depth_direction,
                        'clipped': value.axis_kind in ('enters', 'leaves', 'clipped')}
                ids.append(axis_fact.fact_id)
        if support or objects or slivers:
            self.emit(SECTION_DETAIL, 'composition_v1', tuple(ids),
                      {'support': support, 'objects': objects, 'axis': axis,
                       'slivers': slivers})

    def _screen_order(self, shot_id):
        characters = [fact for fact in self.facts(Predicate.SCREEN_BOUNDS, shot=shot_id)
                      if self.entities.get(fact.subject_id) is not None
                      and self.entities[fact.subject_id].is_character]
        if len(characters) < 2:
            for fact in self.facts(Predicate.SCREEN_OVERLAP, shot=shot_id):
                if not fact.object_id:
                    continue
                if self.entities.get(fact.subject_id) is None or \
                        self.entities.get(fact.object_id) is None:
                    continue
                if not self.entities[fact.subject_id].is_character or \
                        not self.entities[fact.object_id].is_character:
                    continue
                self.emit(SECTION_DETAIL, 'screen_overlap_v1', (fact.fact_id,),
                          {'first': self.name(fact.subject_id),
                           'second': self.name(fact.object_id),
                           'relation': fact.typed_value().relation})
            return
        relations = {}
        overlaps = {}
        ids = []
        for fact in self.facts(Predicate.SCREEN_ORDER, shot=shot_id):
            pair = frozenset((fact.subject_id, fact.object_id))
            value = fact.typed_value()
            if value.separated_axis != 'horizontal':
                continue
            relations[pair] = (fact.subject_id, value.relation)
            ids.append(fact.fact_id)
        for fact in self.facts(Predicate.SCREEN_OVERLAP, shot=shot_id):
            overlaps[frozenset((fact.subject_id, fact.object_id))] = fact.fact_id
        by_bounds = sorted(characters, key=lambda fact: (fact.typed_value().x_min,
                                                         fact.subject_id))
        clusters: list[list[str]] = []
        for fact in by_bounds:
            subject = fact.subject_id
            if not clusters:
                clusters.append([subject])
                continue
            current = clusters[-1]
            disjoint = True
            for member in current:
                relation = relations.get(frozenset((member, subject)))
                if relation is None or relation[1] not in ('left_of', 'right_of'):
                    disjoint = False
                    break
            if disjoint:
                clusters.append([subject])
            else:
                current.append(subject)
                for member in current[:-1]:
                    overlap = overlaps.get(frozenset((member, subject)))
                    if overlap is not None and overlap not in ids:
                        ids.append(overlap)
        if len(clusters) == len(characters):
            # Every adjacent pair is disjoint; state the order as one sentence.
            names = [self.name(item) for item in [cluster[0] for cluster in clusters]]
            self.emit(SECTION_DETAIL, 'screen_order_v1', tuple(ids),
                      {'single': True,
                       'text': 'From screen-left to screen-right: ' + _join(names) + '.',
                       'groups': [names]})
            return
        groups = [[self.name(item) for item in cluster] for cluster in clusters]
        self.emit(SECTION_DETAIL, 'screen_order_v1', tuple(ids), {'single': False,
                                                                   'groups': groups})

    def _background(self, shot_id):
        walls = []
        ids = []
        for fact in self.facts(Predicate.SCREEN_BOUNDS, shot=shot_id, include_supporting=True):
            entity = self.entities.get(fact.subject_id)
            if entity is None or entity.kind != 'wall':
                continue
            value = fact.typed_value()
            visibility = self.one(Predicate.VISIBILITY, fact.subject_id, shot_id, include_supporting=True)
            if visibility is None or visibility.typed_value().category != 'V' or \
                    visibility.typed_value().basis != 'raster_visible':
                continue
            area_fact = self.one(Predicate.SCREEN_AREA, fact.subject_id, shot_id, include_supporting=True)
            walls.append({'side': self._wall_sides.get(fact.subject_id, 'internal'),
                          'label': _clean(self.labels[fact.subject_id]),
                          'region': value.region_horizontal,
                          'picture': self._wall_picture(entity),
                          'span_x': _architecture_span(value.x_min, value.x_max)})
            ids.extend(self._ids(fact, area_fact, visibility, self.one(Predicate.IDENTITY, fact.subject_id),
                                 self.one(Predicate.REFERENCE, fact.subject_id)))
        opening_links = self.opening_links(shot_id)
        openings = []
        for opening_id, targets, evidence in opening_links:
            entity = self.entities[opening_id]
            visible = [(_the(_clean(self.labels[target])) if self.entities[target].kind == 'wall'
                        else self.the(target)) for target in targets]
            openings.append({'label': self.name(opening_id),
                             'picture': self._wall_picture(entity), 'visible': visible})
            ids.extend(evidence)
        if walls or openings:
            walls.sort(key=lambda item: (item['span_x'] or '', item['label']))
            self.emit(SECTION_DETAIL, 'background_v1', tuple(ids),
                      {'walls': walls, 'openings': openings})

    def opening_links(self, shot_id):
        """Return existing through-opening results as entity IDs and evidence."""
        links = []
        camera = self.one(Predicate.CAMERA, 'camera', shot_id)
        if camera is not None:
            aspect_parts = self.registry.aspect.split(':')
            aspect = (float(aspect_parts[0]) / float(aspect_parts[1])
                      if len(aspect_parts) == 2 else float(aspect_parts[0]))
            for fact in self.registry.facts:
                if fact.predicate != Predicate.PROJECTED_BOUNDS or fact.shot_id != shot_id:
                    continue
                entity = self.entities.get(fact.subject_id)
                if (entity is None or entity.kind not in ('opening', 'placeholder')
                        or not fact.typed_value().intersects_frame
                        or (entity.kind == 'placeholder' and not re.search(
                            r'\bopening\b|\bopen(?:ed)?\s+(?:passage|doorway|portal|archway|door|window)\b',
                            entity.label + ' ' + entity.description, re.I))):
                    continue
                visible, evidence = [], []
                for bound in self.facts(Predicate.SCREEN_BOUNDS, shot=shot_id,
                                        include_supporting=True):
                    target = self.entities.get(bound.subject_id)
                    if target is None or target.is_character or target.kind not in ('wall', 'object'):
                        continue
                    visibility = self.one(Predicate.VISIBILITY, bound.subject_id, shot_id,
                                          include_supporting=True)
                    depth = self.one(Predicate.DEPTH, bound.subject_id, shot_id,
                                     include_supporting=True)
                    if (visibility is None or depth is None
                            or visibility.typed_value().category != 'V'
                            or visibility.typed_value().basis != 'raster_visible'
                            or not _through_opening(camera.typed_value(), entity,
                                                    bound.typed_value(), depth.typed_value(), aspect)):
                        continue
                    visible.append(bound.subject_id)
                    evidence.extend(self._ids(bound, visibility, depth,
                                              self.one(Predicate.IDENTITY, bound.subject_id,
                                                       include_supporting=True)))
                if visible:
                    ids = list(self._ids(fact, camera,
                                         self.one(Predicate.VISIBILITY, fact.subject_id, shot_id,
                                                  include_supporting=True),
                                         self.one(Predicate.POSITION, fact.subject_id,
                                                  include_supporting=True),
                                         self.one(Predicate.REFERENCE, fact.subject_id,
                                                  include_supporting=True)))
                    ids.extend(evidence)
                    links.append((fact.subject_id, visible, ids))
        return links

    def _changes(self, shot_id):
        camera, scale, visibility, character = [], [], [], []
        ids = []
        for fact in self.facts(Predicate.CAMERA_MOVE, shot=shot_id):
            value = fact.typed_value()
            if value.at_s is None:
                continue
            camera.append({'start': _time(value.at_s), 'end': _time(value.end_s or value.at_s),
                           'distance': self._num(value.distance_m), 'toward': value.toward,
                           'detail': value.detail})
            ids.append(fact.fact_id)
        for fact in self.facts(Predicate.SCALE_CHANGE, shot=shot_id):
            value = fact.typed_value()
            scale.append({'time': _time(value.at_s), 'label': self.name(fact.subject_id),
                          'before': value.before, 'after': value.after})
            ids.append(fact.fact_id)
        for fact in self.facts(Predicate.VISIBILITY_CHANGE, shot=shot_id):
            value = fact.typed_value()
            visibility.append({'time': _time(value.at_s), 'label': self.name(fact.subject_id),
                               'before': value.before, 'after': value.after,
                               'cause': value.cause, 'detail': value.detail})
            ids.append(fact.fact_id)
        for fact in self.facts(Predicate.CHARACTER_MOVE, shot=shot_id):
            value = fact.typed_value()
            character.append({'start': _time(value.at_s), 'end': _time(value.end_s or value.at_s),
                              'label': self.name(fact.subject_id),
                              'distance': self._num(value.distance_m), 'toward': value.toward})
            ids.append(fact.fact_id)
        if ids:
            self.emit(SECTION_DETAIL, 'changes_v1', tuple(ids),
                      {'camera': camera, 'scale': scale, 'visibility': visibility,
                       'character': character},
                      direct_fact_ids=tuple(ids))

    # public -----------------------------------------------------------------------------------------------------
    def subject_numbers(self):
        visible_characters = []
        for fact in self.plan.selected:
            if fact.predicate == Predicate.SCREEN_BOUNDS:
                entity = self.entities.get(fact.subject_id)
                if entity is not None and entity.is_character:
                    visible_characters.append(fact.subject_id)
        ordered = sorted({item for item in visible_characters},
                         key=lambda item: (self.entities[item].picture is None,
                                           self.entities[item].picture or 0,
                                           self.name(item)))
        return {identity: index + 1 for index, identity in enumerate(ordered)}

    def realize(self):
        self._world()
        shots = tuple(sorted(self.shots.values(), key=lambda item: item.index))
        for index, shot in enumerate(shots):
            self._shot_intro(shot.shot_id, index)
            self._camera(shot.shot_id)
            bounds = self.facts(Predicate.SCREEN_BOUNDS, shot=shot.shot_id)
            if bounds:
                self.emit(SECTION_DETAIL, 'frame_scope_v1', (bounds[0].fact_id,), {})
            self._cast(shot.shot_id)
            self._absence(shot.shot_id)
            self._screen_order(shot.shot_id)
            self._background(shot.shot_id)
            self._composition(shot.shot_id)
            self._changes(shot.shot_id)
        return self.bindings(shots)

    def bindings(self, shots=None):
        shots = shots or tuple(sorted(self.shots.values(), key=lambda item: item.index))
        numbers = self.subject_numbers()
        ordered = sorted(numbers, key=lambda item: numbers[item])
        character_pictures = {entity.picture for entity in self.registry.entities
                              if entity.is_character and entity.picture is not None}
        pictures = tuple(sorted({int(item) for item in re.findall(
            r'<Picture (\d+)>', self.registry.author_text)}))
        environment_pictures = tuple(item for item in pictures if item not in character_pictures)
        if not environment_pictures:
            environment_pictures = pictures
        return SpatialRealization(
            fragments=tuple(self.fragments), labels=tuple(self.labels.items()),
            subject_numbers=tuple((identity, numbers[identity]) for identity in ordered),
            environment_subject=len(numbers) + 1,
            environment_pictures=environment_pictures,
            visible_characters=tuple(ordered),
            shots=tuple((shot.shot_id, shot.start_s, shot.end_s) for shot in shots))


# --- claim guard ------------------------------------------------------------------------------------------------


def audit_claims(fragments, registry: FactRegistry) -> None:
    """Reject words that assert a relation the fragment's facts do not establish."""
    by_id = registry.by_id()
    for fragment in fragments:
        facts = [by_id[item] for item in fragment.fact_ids if item in by_id]
        text = fragment.text.lower()
        predicates = {fact.predicate for fact in facts}
        if re.search(r'\bfills?\b|\bfilling\b|\bdominates?\b|\bcentered\b|\bcentre of the frame\b',
                     text):
            raise ClaimError(f'{fragment.fragment_id}: unverified size or centring claim')
        if 'in front of' in text:
            raise ClaimError(f'{fragment.fragment_id}: unverified "in front of" claim')
        if re.search(r'\btouch(es|ing)?\b', text) and Predicate.CONTACT not in predicates:
            if not any(fact.predicate == Predicate.SCREEN_OVERLAP for fact in facts):
                raise ClaimError(f'{fragment.fragment_id}: contact is not established')
        if 'resting on' in text and Predicate.SUPPORT not in predicates:
            raise ClaimError(f'{fragment.fragment_id}: support is not established')
        if 'completely visible' in text:
            if Predicate.CROP in predicates or Predicate.OCCLUSION in predicates:
                raise ClaimError(f'{fragment.fragment_id}: complete visibility contradicts crop or occlusion')
        if re.search(r'\bbehind\b', text):
            supported = any(
                (fact.predicate == Predicate.VISIBILITY and fact.typed_value().category == 'B')
                or (fact.predicate == Predicate.CAMERA_VIEW
                    and fact.typed_value().camera_side == 'rear')
                or (fact.predicate == Predicate.RELATIVE_POSITION
                    and (fact.typed_value().vertical_relation == 'behind'
                         or fact.typed_value().local_forward == 'behind'))
                or (fact.predicate == Predicate.OCCLUSION
                    and fact.typed_value().relation == 'fully_occluded')
                or (fact.predicate == Predicate.VISIBILITY_CHANGE
                    and fact.typed_value().after in ('BEHIND', 'B'))
                for fact in facts)
            if not supported:
                raise ClaimError(f'{fragment.fragment_id}: "behind" is not established by its facts')
        if re.search(r'\bacross\b', text):
            supported = any(
                (fact.predicate == Predicate.CAMERA and fact.typed_value().axis_relation == 'across')
                or (fact.predicate == Predicate.ORIENTATION
                    and fact.typed_value().relation == 'across')
                or fact.predicate == Predicate.SCREEN_AXIS
                for fact in facts)
            if not supported:
                raise ClaimError(f'{fragment.fragment_id}: "across" is not established by its facts')
        if re.search(r'\balong\b', text):
            supported = any(
                (fact.predicate == Predicate.CAMERA and fact.typed_value().axis_relation == 'along')
                or (fact.predicate == Predicate.ORIENTATION
                    and fact.typed_value().relation == 'along')
                or (fact.predicate == Predicate.RELATIVE_POSITION
                    and fact.typed_value().relation in ('station', 'near_wall'))
                or fact.predicate == Predicate.SCREEN_AXIS
                for fact in facts)
            if not supported:
                raise ClaimError(f'{fragment.fragment_id}: "along" is not established by its facts')
        if re.search(r'\bleft of\b|\bright of\b|screen-left to screen-right', text):
            supported = any(fact.predicate == Predicate.SCREEN_ORDER for fact in facts)
            if not supported:
                raise ClaimError(f'{fragment.fragment_id}: a left-to-right order is not established')
        if re.search(r'\boverlap', text) and not any(
                fact.predicate in (Predicate.SCREEN_OVERLAP, Predicate.SCREEN_ORDER)
                for fact in facts):
            raise ClaimError(f'{fragment.fragment_id}: an interval overlap is not established')
        if re.search(r'\bhidden\b', text) and not any(
                (fact.predicate == Predicate.OCCLUSION)
                or (fact.predicate == Predicate.VISIBILITY
                    and fact.typed_value().category == 'H')
                or (fact.predicate == Predicate.VISIBILITY_CHANGE
                    and fact.typed_value().after in ('OCCLUDED', 'H'))
                for fact in facts):
            raise ClaimError(f'{fragment.fragment_id}: a hidden claim is not established')
