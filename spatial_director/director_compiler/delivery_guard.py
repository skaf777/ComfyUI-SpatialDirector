"""Deterministic H3 delivery guard. No new nodes, models or geometry.

The transport is an explicit declaration, not proof of actual ComfyUI wiring.
The cast guard is restricted to corroborated raster facts. Natural-language
semantic accuracy and sampled video accuracy are never marked as proven here.
"""
from __future__ import annotations

import json
import re
from decimal import Decimal

from .speech_ir import SpeechIRError, speech_ir_document

ROLE = ('camera, cuts, framing, blocking, screen positions, relative scale and '
        'represented occlusions; replace proxy appearance with the assigned visual references')
FIELDS = ('subject_definitions', 'summary', 'retention_analysis', 'detailed_description',
          'overall_soundscape', 'non_diegetic_music')
HEADER = re.compile(r'^(' + '|'.join(FIELDS) + r'):[ \t]*$', re.M)
SHOT = re.compile(r'\[Shot (\d+)\]')
VIDEO = re.compile(r'<Video\s+(\d+)>')
AUDIO = re.compile(r'<Audio\s+(\d+)>')
PICTURE = re.compile(r'<Picture\s+(\d+)>')
CARDINAL = {'north': 'north', 'south': 'south', 'east': 'east', 'west': 'west'}

# The production workflow always binds one structural previs and one voice reference.
# An absent declaration therefore means this assignment, never "unknown": Audio 1 is
# wired directly to MiniMax H3 and is not visible on any SpatialDirector media input.
PRODUCTION_PREVIS = 1
PRODUCTION_AUDIO = 1
AUDIO_DECLARATION = ('AUDIO | declared | <Audio 1> | voice characteristics reference; '
                     'dialogue text and timing supplied by the structured speech contract')
AUDIO_DEFINITION = ('<Audio 1> is the voice reference for the assigned speaker. It supplies '
                    'vocal characteristics, not dialogue wording or timing.')
AUDIO_RETENTION = ('<Audio 1> (voice characteristics): reference - preserve the assigned voice '
                   'characteristics while speaking the scripted dialogue.')
AUDIO_CONFLICT = re.compile(r'(?im)^[ \t]*No audio reference is assigned for this take\.?[ \t]*\r?\n?')


def canonical(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _authored_previs(author_text):
    matches = set()
    for line in (author_text or '').splitlines():
        if not line.startswith('SOURCE AUTHORITY:'):
            continue
        matches.update(int(n) for n in re.findall(
            r'<Video ([1-9]\d*)>\s+is the corresponding previs\b', line, re.I))
    if len(matches) > 1:
        raise ValueError('PREVIS_BINDING_CONFLICT: multiple authored structural-video numbers')
    return next(iter(matches), None)


def resolve_transport(card, text='', *, author_text=''):
    """A single declared assignment, not a media input. Blank means the production profile.

    The production workflow always uses ``<Video 1>`` and ``<Audio 1>``.  An absent
    key is therefore filled with the production assignment, not with "unknown": the
    voice reference is wired directly to MiniMax H3 and never appears on a
    SpatialDirector media input.  An explicit declaration still wins, and an audio
    number that contradicts the single production voice reference is a configuration
    error.
    """
    declared = json.loads(text) if text and text.strip() else {}
    if not isinstance(declared, dict) or set(declared) - {'previs', 'pictures', 'audio'}:
        raise ValueError('REFERENCE TRANSPORT: expected an object with previs, pictures, audio')
    data = dict(declared)
    defaulted = set()
    if 'previs' not in data:
        data['previs'] = PRODUCTION_PREVIS
        defaulted.add('previs')
    if 'audio' not in data:
        data['audio'] = [PRODUCTION_AUDIO]
        defaulted.add('audio')
    n = data['previs']
    if type(n) is not int or n < -1:
        raise ValueError('previs must be -1 (unknown), 0 (absent), or a positive ordinal')
    old = card.video_number
    if old is not None and n >= 0 and old != n:
        raise ValueError(f'PREVIS_BINDING_CONFLICT: RCS declares {old}, Director Input declares {n}')
    if n > 0:
        result = {'state': 'declared', 'number': n, 'role': ROLE,
                  'source': 'production_profile' if 'previs' in defaulted else 'director_input'}
    elif n == 0:
        result = {'state': 'absent', 'number': None, 'source': 'director_input'}
    elif old is not None:
        result = {'state': 'declared', 'number': old, 'source': 'rcs_metadata', 'role': ROLE}
    else:
        authored = _authored_previs(author_text)
        if authored is not None:
            result = {'state': 'declared', 'number': authored, 'source': 'storyboard_declaration', 'role': ROLE}
        else:
            result = {'state': 'unknown', 'number': None, 'source': 'not_declared'}
    for key in ('pictures', 'audio'):
        values = data.get(key)
        if values is not None and (not isinstance(values, list) or
                any(type(v) is not int or v < 1 for v in values) or
                len(set(values)) != len(values)):
            raise ValueError(f'REFERENCE TRANSPORT: invalid or duplicate {key} ordinal')
        result[key] = sorted(values) if values is not None else None
    audio = result['audio']
    if audio not in (None, []):
        if audio != [PRODUCTION_AUDIO]:
            raise ValueError(
                f'CONFIGURATION_CONFLICT: audio {audio} contradicts the production '
                f'<Audio {PRODUCTION_AUDIO}> voice reference; one take has one voice reference')
        result['audio_declaration'] = AUDIO_DECLARATION
    if 'previs' in defaulted:
        authored = _authored_previs(author_text)
        if authored is not None and authored != PRODUCTION_PREVIS:
            raise ValueError(
                f'CONFIGURATION_CONFLICT: the authored source declares <Video {authored}> '
                f'but the production workflow uses <Video {PRODUCTION_PREVIS}>')
    result['production_profile'] = {'previs', 'audio'} <= defaulted
    if result['pictures'] is not None:
        expected = {x.picture_number for x in card.identities if x.picture_number is not None}
        if getattr(card, 'structured', False):
            expected.update(card.environment_pictures)
        else:
            expected.update(map(int, PICTURE.findall(card.environment_text or '')))
        environment = getattr(card, 'environment', None)
        if not getattr(card, 'structured', False):
            expected.update(map(int, PICTURE.findall(getattr(environment, 'description', '') or '')))
        if expected - set(result['pictures']):
            raise ValueError(f'PICTURE_TRANSPORT_CONFLICT: missing declared images {sorted(expected - set(result["pictures"]))}')
    return result


def request_view(rcs, transport):
    """Display-only overlay; original RCS bytes/hash remain immutable in packet.

    This is not a second RCS export. The request names this derived view and its
    hash independently; source hash remains the one from the Render.
    """
    original = rcs
    origins = {'director_input': 'DIRECTOR_INPUT',
               'storyboard_declaration': 'STORYBOARD_DECLARATION',
               'production_profile': 'PRODUCTION_PROFILE'}
    if transport['state'] == 'declared' and transport['source'] in origins:
        n = transport['number']
        origin = origins[transport['source']]
        line = f'VIDEO | video | C | resolved previs | - | <Video {n}> | - | {origin} | declared'
        rcs = re.sub(r'^VIDEO \| unassigned[^\r\n]*', lambda _: line, rcs, count=1, flags=re.M)
        if '[/IDENTITY]' in rcs and not re.search(r'^<Video\s+\d+>\s*\|', rcs, re.M):
            rcs = rcs.replace('[/IDENTITY]', f'<Video {n}> | {ROLE}.\n[/IDENTITY]', 1)
        rcs = rcs.replace('the resolved scene card specifies the spatial and cinematic structure',
                          f'<Video {n}> specifies the spatial and cinematic structure')
        rcs = rcs.replace('DIAGNOSTIC | Video reference assignment is not supplied.',
                          'DIAGNOSTIC | Render did not know the video assignment; the downstream semantic declaration supplies its number, not proof of routing.')
    if transport['audio'] == []:
        rcs = rcs.replace('Task: Ref2VA reference generation + audio reference.',
                          'Task: Ref2VA reference generation.')
        rcs = rcs.replace('AUDIO | unassigned | no reference audio number is supplied',
                          'AUDIO | absent | downstream transport declares no audio reference')
    elif transport.get('audio') == [PRODUCTION_AUDIO]:
        rcs = rcs.replace('AUDIO | unassigned | no reference audio number is supplied',
                          AUDIO_DECLARATION)
        rcs = rcs.replace('Task: Ref2VA reference generation.',
                          'Task: Ref2VA reference generation + audio reference.')
    if original != rcs:
        rcs = re.sub(r'(?m)^CONTEXT_SHA256=', 'SOURCE_CONTEXT_SHA256=', rcs, count=1)
        rcs = re.sub(r'(?m)^TRANSPORT \|[^\r\n]*',
                     'TRANSPORT | downstream declaration supersedes Render-time unknowns; physical routing is not independently verified.', rcs)
    return rcs


def _decimal(value):
    try:
        n = Decimal(str(value))
        return n if n.is_finite() else None
    except (ValueError, ArithmeticError, TypeError):
        return None


def _num(value):
    n = _decimal(value)
    return format(n.normalize(), 'f') if n is not None else None


def _clock(value):
    ms = int((Decimal(str(value))*1000).quantize(Decimal('1')))
    return f'{ms//60000:02d}:{(ms//1000)%60:02d}.{ms%1000:03d}'


def _tag(binding):
    return f'{binding[0]} (<Subject {binding[1]}>, <Picture {binding[2]}>)'


def _enum(x):
    return getattr(x, 'value', x)


def speech_spec(registry, card):
    """The protected typed speech block of the delivery contract.

    Values come from ``registry.speech`` and the identity registry of the same
    Render; nothing is read from RCS prose, obligations or a model answer.  The
    block lives inside ``delivery_spec_json``, which is part of the contract body
    and therefore of the contract hash and the packet id.
    """
    try:
        return speech_ir_document(registry, card)
    except SpeechIRError as exc:
        raise ValueError(str(exc)) from exc


def _facts(registry, predicate, shot=None):
    source = registry.facts if shot is None else registry.in_shot(shot)
    return [f for f in source if _enum(f.predicate) == predicate and
            _enum(f.certainty) != 'unresolved']


def _anchor(registry, entity_id, binding):
    """Use a unique initial station only for actors without resolved movement.

    Do not infer the screen side or the camera side from a world coordinate.
    """
    if any(f.subject_id == entity_id and _enum(f.predicate) == 'character_move'
           for f in registry.facts):
        return None
    all_stations = [f for f in registry.facts if _enum(f.predicate) == 'relative_position'
                    and f.subject_id == entity_id and f.typed_value().relation == 'station']
    stations = [f for f in all_stations if _enum(f.certainty) == 'resolved' and f.shot_id is None]
    if len(stations) != 1 or len(all_stations) != 1:
        return None
    fact = stations[0]
    v = fact.typed_value()
    parent = registry.entity_map().get(v.parent_id)
    side = CARDINAL.get(v.side_world)
    if parent is None or not side or not parent.label or not parent.label.isascii():
        return None
    # No raw IDs, only a stable role plus the actual source name.
    end = CARDINAL.get(v.end)
    parts = [f'{_tag(binding)} is positioned at the {side} side of {parent.label}']
    sources = [fact.fact_id]
    d = _num(v.distance_to_end_m)
    if end and d is not None:
        parts.append(f'{d} m from its {end} end')
    distances = [f for f in _facts(registry, 'distance') if f.subject_id == entity_id
                 and f.shot_id is None and f.object_id == v.parent_id
                 and _enum(f.certainty) == 'resolved'
                 and f.typed_value().measurement == 'base_point_to_footprint']
    if len(distances) == 1:
        gap = _num(distances[0].typed_value().distance_m)
        if gap is not None:
            parts.append(f'{gap} m from its nearest edge')
            sources.append(distances[0].fact_id)
    return {'sentence': ', '.join(parts) + '.', 'fact_ids': sources,
            'entity_id': entity_id, 'parent_id': v.parent_id, 'label': binding[0],
            'subject': binding[1], 'picture': binding[2], 'parent_label': parent.label,
            'side': side, 'end': end, 'end_distance': d,
            'edge_distance': gap if len(distances) == 1 else None}


def _placeholder_references(spec):
    """Appearance belongs to the take, independently of any shot evidence."""
    pictures = spec['transport'].get('pictures')
    for owner in spec.get('reference_owners', ()):
        if owner.get('kind') != 'placeholder' or owner.get('picture') is None:
            continue
        picture = owner['picture']
        if pictures is not None and picture not in pictures:
            raise ValueError(f'PICTURE_TRANSPORT_CONFLICT: {owner["entity_id"]} needs Picture {picture}')
        label = ' '.join((owner.get('label') or owner['entity_id']).split())
        description = ' '.join((owner.get('description') or '').split()).rstrip('.')
        if any(ch in label for ch in '<>[]'):
            label = owner['entity_id']
        if description and description != label and not any(ch in description for ch in '<>[]'):
            label += ' (' + description + ')'
        yield f'Use <Picture {picture}> for the appearance of {label} wherever visible.'


def _environment_bindings(registry, sid):
    """Join authored reference owners with opening-frame evidence by stable ID."""
    from collections import defaultdict
    rows = defaultdict(list)
    for fact in registry.in_shot(sid):
        rows[fact.subject_id, _enum(fact.predicate)].append(fact)
    bindings = []
    for entity in getattr(registry, 'entities', ()):
        key = entity.source_id
        states = rows[key, 'visibility']
        if len(states) != 1 or entity.is_character or not entity.present or entity.picture is None:
            continue
        state = states[0].typed_value()
        plane = state.category == 'P' and state.projection_status == 'in_frame'
        raster = (state.category == 'V' and state.basis == 'raster_visible'
                  and _enum(states[0].certainty) != 'unresolved')
        if not (plane or raster):
            continue
        bounds = []
        for fact in rows[key, 'projected_bounds' if plane else 'screen_bounds']:
            value = fact.typed_value()
            if plane and value.intersects_frame:
                bounds.append((value.clipped_x_min, value.clipped_x_max, fact.fact_id))
            elif raster and value.bounds_type == 'visible':
                bounds.append((value.x_min, value.x_max, fact.fact_id))
        if plane and len(bounds) != 1:
            continue
        span = ''
        ids = [states[0].fact_id]
        if len(bounds) == 1:
            left, right, fid = bounds[0]
            if left is None or right is None or not 0 <= left < right <= 1:
                continue
            if right <= Decimal('0.5'):
                span = ' on the left'
            elif left >= Decimal('0.5'):
                span = ' on the right'
            elif left == 0 and right == 1:
                span = ' across the frame'
            else:
                span = ' across the centre'
            ids.append(fid)
        # Keep authored text on a single line and exclude prompt control tokens.
        name = ' '.join((entity.description or entity.kind).split()).rstrip('.')
        if not name or any(ch in name for ch in '<>[]'):
            name = entity.kind
        ref = f'<Picture {entity.picture}>'
        evidence = 'projection' if plane else 'raster'
        if plane and entity.kind == 'placeholder':
            label = ' '.join((entity.label or '').split()).rstrip('.')
            if label and not any(ch in label for ch in '<>[]'):
                name = label if name in (entity.kind, label) else f'{label} ({name})'
            visibility = {'proxy_visible': 'visible',
                          'proxy_partly_occluded': 'partly occluded',
                          'proxy_fully_occluded': 'fully occluded'}.get(state.basis)
            if visibility:
                evidence = 'proxy'
                sentence = f'At shot opening{span}, {name} {ref} is {visibility}.'
            else:
                sentence = (f'At shot opening{span}, use {ref} only where visible for {name}. '
                            'Preserve foreground occlusions.')
        elif plane:
            sentence = (f'At shot opening{span}, use {ref} only where visible for this feature: '
                        f'{name}. Preserve foreground occlusions.')
        else:
            sentence = f'At shot opening{span}, use {ref} for this visible feature: {name}.'
        bindings.append(dict(entity_id=key, picture=entity.picture, fact_ids=ids,
                             evidence=evidence, sentence=sentence))
    return bindings


def build_spec(registry, card, transport, codes):
    """Build from existing typed facts and RCS visibility-scope records, not LLM text."""
    identities = {x.label.casefold(): x for x in card.identities}
    chars = {}
    for e in registry.characters():
        identity = identities.get(e.label.casefold())
        chars[e.source_id] = (e.label, identity.subject_number, identity.picture_number) if identity else None
    proxies = []
    for eid, binding in chars.items():
        if not binding or binding[2] is None:
            continue
        colors = {f.typed_value().proxy_color for f in _facts(registry, 'reference_binding')
                  if f.subject_id == eid and f.typed_value().proxy_color}
        if len(colors) == 1:
            color = next(iter(colors))
            if re.fullmatch(r'[A-Za-z][A-Za-z -]{0,30}', color):
                proxies.append({'entity_id': eid, 'label': binding[0],
                                'subject': binding[1], 'picture': binding[2], 'color': color})
    shots = []
    for shot in sorted(card.shots, key=lambda x: x.number):
        sid = shot.shot_id
        fs = [f for f in registry.in_shot(sid) if _enum(f.predicate) == 'visibility'
              and f.subject_id in chars]
        grouped = {e: [f for f in fs if f.subject_id == e] for e in chars}
        known = all(len(g) == 1 and _enum(g[0].certainty) != 'unresolved'
                    and g[0].typed_value().category in ('V','P','H','B','O','E','N')
                    for g in grouped.values())
        opening = sorted(e for e,g in grouped.items() if len(g) == 1 and
                         _enum(g[0].certainty) == 'raster_confirmed' and g[0].typed_value().category == 'V')
        # Visible bounds provide independent corroboration, not another projection.
        bounds = {f.subject_id for f in _facts(registry, 'screen_bounds', sid)
                  if f.subject_id in chars and f.typed_value().bounds_type == 'visible'}
        known = known and set(opening) == bounds and all(chars[e] and chars[e][2] is not None for e in opening)
        known = known and set(opening) == {e for e,g in grouped.items() if len(g)==1 and g[0].typed_value().category=='V'}
        # VISIBILITY_SCOPE is derived from raster samples, not from intended cast.
        scopes = [r for r in card.records if r.shot_id == sid and r.section == 'SHOTS'
                  and (r.kind == 'VISIBILITY_SCOPE' if getattr(card, 'structured', False)
                       else re.search(r'\bVISIBILITY_SCOPE\s*\|', r.text))]
        moves = [f for f in registry.in_shot(sid) if _enum(f.predicate) == 'visibility_change'
                 and f.subject_id in chars]
        scope = scopes[0] if len(scopes)==1 else None
        exact = False
        union = None
        absent = []
        if scope is not None and getattr(card, 'structured', False):
            data = scope.data or {}
            if not data.get('missing'):
                union = set(data.get('union', ()))
                common = set(data.get('common', ()))
                full_frames = data.get('frame_count') == shot.last_frame-shot.first_frame+1
                if full_frames:
                    absent = sorted(set(chars) - union)
                exact = known and common == union and full_frames and not moves and union == set(opening)
        elif scope is not None and 'sampled_states_missing=' not in scope.text:
            # RCS records carry compact P-codes, not source IDs. Parse only the
            # explicit visibility keys; never infer membership from all tokens.
            fields = dict((k.strip(),v.strip()) for token in scope.text.split('|')
                          if '=' in token for k,v in [token.split('=',1)])
            members=[]
            for key in ('confirmed','present_in_all_frames','appears_in_some_frames','union'):
                value=fields.get(key,'').split(' in every sampled frame')[0]
                members.extend(item.split(':',1)[0].strip() for item in value.split(',') if item.strip())
            if all(c in codes and codes[c] in chars for c in members):
                union = {codes[c] for c in members}
            constant = (('confirmed' in fields and 'in every sampled frame' in scope.text)
                        or ('present_in_all_frames' in fields and 'appears_in_some_frames' not in fields)
                        or (union == set() and 'union' in fields))
            count=fields.get('frames','')
            full_frames=count.isdigit() and int(count)==shot.last_frame-shot.first_frame+1
            if (full_frames and union is not None and
                    ('union' in fields or 'present_in_all_frames' in fields or
                     ('confirmed' in fields and 'in every sampled frame' in scope.text))):
                absent = sorted(set(chars) - union)
            exact = known and constant and full_frames and not moves and union == set(opening)
        if union is not None and not set(opening) <= union:
            known = False
        peripheral = sorted(e for e, group in grouped.items()
                            if len(group) == 1 and group[0].typed_value().category == 'E'
                            and chars[e] and chars[e][2] is not None)
        sentence = None
        if known:
            names = ', '.join(_tag(chars[e]) for e in opening)
            scope_text = 'throughout this shot' if exact else 'at the opening of this shot'
            if peripheral:
                # Raster visibility is evidence about the structural reference,
                # not an exclusion rule for the selected peripheral cast in H3.
                if opening:
                    verb = 'is' if len(opening) == 1 else 'are'
                    sentence = f'{names} {verb} visible {scope_text}.'
            elif not opening:
                sentence = f'No character is visible {scope_text}.'
            else:
                noun = 'character is' if len(opening)==1 else 'characters are'
                sentence = f'Exactly {len(opening)} {noun} visible {scope_text}: {names}.'
        anchors = [a for e in opening if known and chars[e] and (a := _anchor(registry,e,chars[e]))]
        shots.append({'number':shot.number,'shot_id':sid,'cast_sentence':sentence,
                      'cast_scope':'whole_shot' if exact else 'opening' if known else 'unverified',
                      'visible':opening if known else [], 'scope_record':scope.record_id if scope else None,
                      'visibility_fact_ids':[f.fact_id for f in fs], 'anchors':anchors,
                      'absent_all_frames': absent})
        environment = _environment_bindings(registry, sid)
        if environment and transport.get('pictures') is not None:
            missing = {item['picture'] for item in environment} - set(transport['pictures'])
            if missing:
                raise ValueError(f'PICTURE_TRANSPORT_CONFLICT: missing environment images {sorted(missing)}')
        if environment:
            shots[-1]['environment_bindings'] = environment
        if peripheral:
            shots[-1]['peripheral'] = peripheral
    return {'schema':'spatialdirector.h3_delivery/1','transport':transport,
            'audio_reference': ({'number':PRODUCTION_AUDIO,'role':'voice characteristics',
                                 'declaration':AUDIO_DECLARATION}
                                if transport.get('audio')==[PRODUCTION_AUDIO] else None),
            **speech_spec(registry, card),
            'shots':shots,'proxies':proxies,
            'reference_owners': [
                {'entity_id': entity.source_id, 'label': entity.label,
                 'picture': entity.picture, 'kind': entity.kind,
                 **({'description': entity.description} if entity.kind == 'placeholder' else {})}
                for entity in getattr(registry, 'entities', ())
                if entity.picture is not None and (entity.label or entity.kind == 'placeholder')
            ]}


def _parts(text):
    text=text.replace('\r\n','\n')
    matches = list(HEADER.finditer(text))
    if tuple(m.group(1) for m in matches) != FIELDS:
        return None
    return {m.group(1):text[m.end():matches[i+1].start() if i+1<len(matches) else len(text)].strip()
            for i,m in enumerate(matches)}


def _join_parts(parts):
    return '\n\n'.join(f'{key}:\n{parts[key]}' for key in FIELDS)


def _segments(body):
    ms=list(SHOT.finditer(body))
    return [(int(m.group(1)),m.start(),ms[i+1].start() if i+1<len(ms) else len(body)) for i,m in enumerate(ms)]


def _speech_gap_sentences(context, number):
    shot=next((s for s in context.shots if s.number==number),None)
    if shot is None or not context.complete or not (_spec(context) or {}).get('speech_complete'):
        return []
    events=[e for e in context.speech if e.start_s < shot.end_s and e.end_s > shot.start_s]
    # The existing speech contract may also represent spoken offscreen narration;
    # never impose silence on an interval overlapping any speech event.
    if not events:
        return ['No character speaks or makes speech articulation during this shot.']
    result=[]
    if min(e.start_s for e in events)>shot.start_s:
        result.append(f'Until {_clock(min(e.start_s for e in events))}, no character speaks or makes speech articulation.')
    intervals = sorted((max(shot.start_s, e.start_s), min(shot.end_s, e.end_s)) for e in events)
    cursor = intervals[0][1]
    for start, end in intervals[1:]:
        if start > cursor:
            result.append(f'From {_clock(cursor)} to {_clock(start)}, no character speaks or makes speech articulation.')
        cursor = max(cursor, end)
    if cursor < shot.end_s:
        result.append(f'After {_clock(cursor)}, no further speech or speech articulation occurs in this shot.')
    return result


def _spec(context):
    raw=getattr(context,'delivery_spec_json','')
    return json.loads(raw) if raw else None


def _add_once(body, sentence):
    return body if sentence in body else body.rstrip()+'\n'+sentence


def restore_packet_picture_bindings(prompt, spec):
    """Restore structured picture bindings when a performance prompt is corrected."""
    if not spec:
        return prompt
    parts = _parts(prompt)
    if parts is None:
        return prompt
    for sentence in _placeholder_references(spec):
        parts['summary'] = _add_once(parts['summary'], sentence)
    body = parts['detailed_description']
    shots = {shot['number']: shot for shot in spec.get('shots', ())}
    for number, start, end in reversed(_segments(body)):
        segment = body[start:end]
        trailing = segment[len(segment.rstrip()):]
        for binding in shots.get(number, {}).get('environment_bindings', ()):
            segment = _add_once(segment, binding['sentence'])
        body = body[:start] + segment.rstrip() + trailing + body[end:]
    parts['detailed_description'] = body
    return _join_parts(parts)


def _actor_clauses(segment, anchor):
    """Narrow explicit subject clauses only; do not infer pronoun/coreference."""
    actor = re.escape(anchor['label'])
    subject = rf"<Subject {anchor['subject']}>"
    pattern = rf"(?im)(?:^|(?<=[.!?])\s+)(?:{actor}\s*(?:\([^\n)]*\))?|{subject}\s*(?:{actor})?)\s+(?:stands?|is positioned|is standing|remains|sits?|is seated)\b[^\n.!?]*(?:\.\d+[^\n.!?]*)*"
    # Decimal points are not sentence boundaries.
    clean = re.sub(r'<d>.*?</d>', '', segment, flags=re.S)
    clean = re.sub(r'^\[Shot \d+\]\s*(?:At \d+:\d{2}\.\d{3},\s*)?', '', clean)
    return [m.group(0).strip() for m in re.finditer(pattern, clean)]


def _local_anchor_present(segment, anchor):
    if anchor['sentence'] in segment:
        return True
    if not anchor.get('label'):
        return False
    side = anchor['side']
    end = anchor.get('end')
    ed = anchor.get('end_distance')
    gap = anchor.get('edge_distance')
    for clause in _actor_clauses(segment, anchor):
        lower = clause.lower()
        if not re.search(rf'\b{side}(?:ern)?(?:\s+long)?\s+(?:side|edge)\b', lower):
            continue
        if anchor['parent_label'].lower() not in lower:
            # In project prose, an immediately resolved bench/table alias is
            # not programmatic proof of the particular furniture identity.
            continue
        if end and not re.search(rf'\b{end}(?:ern)?\s+end\b', lower):
            continue
        if ed is not None and not re.search(rf'(?<![\d.]){re.escape(ed)}\s*m\b[^,;]{{0,45}}\bend\b', lower):
            continue
        if gap is not None and not re.search(rf'(?<![\d.]){re.escape(gap)}\s*m\b[^,;]{{0,45}}\bedge\b', lower):
            continue
        return True
    return False


def _anchor_conflicts(segment, anchor):
    """Prove only explicit contradictions; ordinary paraphrases stay unverified."""
    if not anchor.get('label'):
        return []
    out = []
    for clause in _actor_clauses(segment, anchor):
        lower = clause.lower()
        if re.search(r'\b(?:stands?|is positioned|is standing|remains|sits?|is seated)\s+(?:alone\s+)?(?:right\s+|directly\s+|exactly\s+)?(?:at|in)\s+the\s+(?:very\s+)?cent(?:re|er)\s+of\s+the\s+(?:room|laboratory|hall|chamber)\b', lower) and anchor.get('edge_distance') is not None:
            # Not universally a contradiction: a support could itself occupy
            # that location. Treat this as a competing explicit station, not
            # proof of geometric falsity, and request correction against source.
            out.append('room-centre station competes with the protected furniture station: '+clause)
        if anchor['parent_label'].lower() in lower:
            side = re.search(r'\b(north|south|east|west)(?:ern)?(?:\s+long)?\s+(?:side|edge)\s+of\b', lower)
            if side and side.group(1) != anchor['side']:
                out.append('opposite furniture side: '+clause)
            end = re.search(r'\b(?:near|toward|at)\s+(?:its|the)\s+(north|south|east|west)(?:ern)?\s+end\b', lower)
            if end and anchor.get('end') and end.group(1) != anchor['end']:
                out.append('different furniture end: '+clause)
            for field, role in (('end_distance','end'),('edge_distance','edge')):
                expected = _decimal(anchor.get(field))
                matches = re.findall(rf'(?<![\d.])(\d+(?:\.\d+)?)\s*m\b[^,;]{{0,35}}\b{role}\b',lower)
                if expected is not None and len(matches)==1:
                    actual = _decimal(matches[0])
                    if actual is not None and abs(actual-expected)>Decimal('0.01'):
                        out.append(f'different furniture {role} distance: '+clause)
    return out


def _repair_anchor(segment, anchor):
    clauses = _actor_clauses(segment, anchor)
    if len(clauses) != 1 or anchor['parent_label'].casefold() not in clauses[0].casefold():
        return segment
    clause = clauses[0]
    if re.search(r'\b(?:moves?|walks?|turns?|crosses|later|then)\b', clause, re.I):
        return segment
    new = clause
    side = re.compile(r'\b(north|south|east|west)(ern)?(?=\s+(?:long\s+)?(?:side|edge)\s+of\b)', re.I)
    matches = list(side.finditer(new))
    if len(matches) == 1 and anchor.get('side'):
        m = matches[0]
        value = anchor['side'] + ('ern' if m.group(2) else '')
        new = new[:m.start()] + value + new[m.end():]
    end = re.compile(r'(?<=\bthe\s)(north|south|east|west)(ern)?(?=\s+end\b)', re.I)
    matches = list(end.finditer(new))
    if len(matches) == 1 and anchor.get('end'):
        m = matches[0]
        value = anchor['end'] + ('ern' if m.group(2) else '')
        new = new[:m.start()] + value + new[m.end():]
    for field, role in (('end_distance', 'end'), ('edge_distance', 'edge')):
        value = anchor.get(field)
        pattern = re.compile(rf'(?<![\d.])(\d+(?:\.\d+)?)\s*m\b(?=[^,;]{{0,35}}\b{role}\b)', re.I)
        matches = list(pattern.finditer(new))
        if value is not None and len(matches) == 1:
            m = matches[0]
            new = new[:m.start(1)] + str(value) + new[m.end(1):]
    if new == clause or segment.count(clause) != 1:
        return segment
    return segment.replace(clause, new, 1)


def _insert_guard(segment, sentences):
    """Do not insert after continuity markers or inside a dialogue tag."""
    suffix = re.search(r'(?:\s*<scenetrans>\s*)+$', segment)
    point = suffix.start() if suffix else len(segment.rstrip())
    return segment[:point].rstrip()+'\n'+' '.join(sentences)+'\n\n'+segment[point:].lstrip()


def _cast_declaration(segment, guard):
    """Recognize only explicit counts with an explicit visibility time scope."""
    pattern = re.compile(
        r'\b(?:Exactly\s+)?(?P<count>\d+)\s+(?:characters?|people|persons?)\s+'
        r'(?:is|are)\s+visible\s+(?P<scope>throughout (?:this|the) shot|'
        r'at the (?:opening|start) of (?:this|the) shot)(?:\s*:\s*[^.\n]*)?\.', re.I)
    matches = list(pattern.finditer(segment))
    expected_scope = guard.get('cast_scope')
    matches = [m for m in matches if
               (m.group('scope').lower().startswith('throughout') and expected_scope == 'whole_shot') or
               (not m.group('scope').lower().startswith('throughout') and expected_scope == 'opening')]
    if len(matches) != 1:
        return 'unknown', None
    match = matches[0]
    expected = set(re.findall(r'<Subject\s+(\d+)>', guard.get('cast_sentence') or ''))
    actual = set(re.findall(r'<Subject\s+(\d+)>', match.group(0)))
    count = int(match.group('count'))
    if guard.get('peripheral'):
        return 'unknown', None
    if count != len(guard.get('visible', [])) or (actual and actual != expected):
        return 'conflict', match
    if expected and actual != expected:
        return 'unknown', None
    return 'match', match


def _confirmed_offscreen(context, spec):
    shots = spec.get('shots', [])
    if not shots:
        return set()
    return {s.subject_number for s in context.subjects
            if getattr(s, 'entity_id', None) and all(
                s.entity_id not in shot.get('peripheral', []) and
                (s.entity_id in shot.get('absent_all_frames', []) or
                 (shot.get('cast_scope') == 'whole_shot' and s.entity_id not in shot.get('visible', [])))
                for shot in shots)}


def _repair_grouped_offscreen(parts, context, spec, *, correction_mode=False):
    known = {s.subject_number for s in context.subjects
             if s.picture_number is not None}
    defined = {int(m) for m in re.findall(
        r'(?m)^\s*<Subject ([1-9]\d*)>\s*\S', parts['subject_definitions'])}
    seen = {int(m) for m in re.findall(
        r'(?m)^\s*<Subject ([1-9]\d*)>[^:\n]*:\s*(?:fully_preserved|partially_preserved|attribute_transfer|weak_reference)\b',
        parts['retention_analysis'])}
    visible = {int(n) for shot in spec['shots'] for n in re.findall(
        r'<Subject ([1-9]\d*)>', shot.get('cast_sentence') or '')}
    rows = []
    notes = []
    for line in parts['retention_analysis'].splitlines():
        ids = [int(n) for n in re.findall(r'<Subject ([1-9]\d*)>', line)]
        # Recognize the explicit no-retention/offscreen declaration, not arbitrary
        # prose containing the word off-screen. Preserve any other line verbatim.
        is_group = bool(re.fullmatch(
            r'.+?\s+(?:remains?|remain)\s+wholly off[- ]screen;\s*'
            r'no visual retention scope is claimed for (?:them|him|her)\.?',
            line.strip(), re.I))
        if (not is_group or not ids or len(ids) != len(set(ids)) or
                not set(ids) <= known & defined or set(ids) & seen or
                set(ids) & visible or
                (correction_mode and not set(ids) <= _confirmed_offscreen(context, spec))):
            rows.append(line)
            continue
        for number in ids:
            # This is an already assigned portrait role. Do not claim verified
            # absence over the whole take, or generate a portrait in a shot.
            rows.append(f'<Subject {number}>: weak_reference - assigned identity reference only; '
                        'preserve the resolved edit and visibility, without adding an appearance.')
            seen.add(number)
            notes.append(('RETENTION_OFFSCREEN_GROUP',
                          f'<Subject {number}>: normalized an explicit off-screen reference role',
                          'retention_analysis', None))
    if notes:
        parts['retention_analysis'] = '\n'.join(rows)
    return notes


def _has_definition(body, token):
    """Use the same line-start label grammar as _check_h3_format.

    'supplies', 'provides', 'is', etc. are prose, not distinct H3 syntax.
    Real duplicate definition lines still fail the strict checker.
    """
    return any(m and m.group(1) == token and line[m.end():].strip()
               for line in body.splitlines() for m in [_START_LABEL.match(line)])


def _repair_scoped_retention(parts, context, spec, *, correction_mode=False, single=False, skip=0):
    """Normalize explicit reference roles only, with source-owned identities.

    Never convert an arbitrary invalid marker or invent a missing reference.
    Environment Pictures used only as provenance belong to their Subject row.
    Independently defined Pictures (e.g. keyframes) remain untouched.
    """
    definitions = {}
    for line in parts['subject_definitions'].splitlines():
        match = _START_LABEL.match(line)
        if match:
            definitions.setdefault(match.group(1), []).append(line)
    rows = parts['retention_analysis'].splitlines()
    notes = []
    bindings = {s.subject_number: s.picture_number for s in context.subjects
                if s.picture_number is not None}
    visible = {int(n) for shot in spec['shots'] for n in re.findall(
        r'<Subject ([1-9]\d*)>', shot.get('cast_sentence') or '')}
    # The shot guards are positive evidence, not proof of total absence.
    # Require explicit off-screen wording in the draft in addition to the binding.
    for i, line in enumerate(rows):
        m = re.fullmatch(
            r'\s*(<Subject ([1-9]\d*)>)([^:\n]*):\s*assigned appearance only\s*;\s*(.+)',
            line, re.I)
        if not m:
            continue
        label, number, scope, detail = m.groups()
        number = int(number)
        picture = bindings.get(number)
        if (picture is None or number in visible or len(definitions.get(label, [])) != 1
                or (correction_mode and number not in _confirmed_offscreen(context, spec))
                or {int(n) for n in PICTURE.findall(definitions[label][0])} != {picture}
                or set(map(int, PICTURE.findall(scope))) - {picture}
                or sum(bool(_START_LABEL.match(r) and _START_LABEL.match(r).group(1) == label)
                       for r in rows) != 1):
            continue
        if not (re.search(r'\b(?:outside (?:the|both) frames?|off[- ]screen|out of frame)\b', detail, re.I)
                and re.search(r'\bno on[- ]screen retention applies\b', detail, re.I)):
            continue
        if single and skip:
            skip -= 1
            continue
        rows[i] = f'{label}: weak_reference - assigned identity reference only; {detail}'
        notes.append(('RETENTION_OFFSCREEN_ROLE', label+' normalized explicit off-screen identity role',
                      'retention_analysis', None))
        if single:
            parts['retention_analysis'] = '\n'.join(rows)
            return notes

    # Absence in one opening frame is not proof of absence across the take.
    shots = spec.get('shots', [])
    offscreen = _confirmed_offscreen(context, spec) if correction_mode else set()
    if offscreen:
        for subject in context.subjects:
            eid = getattr(subject, 'entity_id', None)
            number = subject.subject_number
            picture = subject.picture_number
            label = f'<Subject {number}>'
            if (not eid or number not in offscreen or picture is None or len(definitions.get(label, [])) != 1 or
                    set(map(int, PICTURE.findall(definitions[label][0]))) != {picture} or
                    any(_START_LABEL.match(row) and _START_LABEL.match(row).group(1) == label for row in rows)):
                continue
            if single and skip:
                skip -= 1
                continue
            row = (f'{label}: weak_reference - assigned identity reference only; '
                   'preserve the resolved edit and visibility, without adding an appearance.')
            rows.append(row)
            notes.append(('RETENTION_SUBJECT_MISSING', row + '; source: complete shot visibility and subject binding',
                          'retention_analysis', None))
            if single:
                parts['retention_analysis'] = '\n'.join(rows)
                return notes

    # A portrait mentioned only as the assigned Subject's source is provenance,
    # provided it has no independent definition and is not shared.
    for number, picture in bindings.items():
        owner = f'<Subject {number}>'
        token = f'<Picture {picture}>'
        if sum(p == picture for p in bindings.values()) != 1 or token in definitions:
            continue
        if any(key != owner and key.startswith('<Subject ') and
               any(token in line for line in values) for key, values in definitions.items()):
            continue
        subject_rows = [(i, _RETAIN.match(row)) for i, row in enumerate(rows)
                        if _START_LABEL.match(row) and _START_LABEL.match(row).group(1) == owner]
        picture_rows = [(i, _RETAIN.match(row)) for i, row in enumerate(rows)
                        if _START_LABEL.match(row) and _START_LABEL.match(row).group(1) == token]
        if (len(definitions.get(owner, [])) != 1 or token not in definitions[owner][0] or
                len(subject_rows) != 1 or len(picture_rows) != 1):
            continue
        owner_i, owner_match = subject_rows[0]
        picture_i, picture_match = picture_rows[0]
        if (owner_match is None or picture_match is None or owner_match.group(2) not in _VISUAL or
                owner_match.group(2) != picture_match.group(2)):
            continue
        tail = rows[picture_i][picture_match.end():].strip().lstrip('-–—').strip()
        if not tail or re.search(r'\b(?:keyframes?|first frame|last frame|composition anchor|storyboard|shot.planning)\b', rows[picture_i], re.I):
            continue
        if single and skip:
            skip -= 1
            continue
        rows[owner_i] = rows[owner_i].rstrip() + f' For {token}: {tail}'
        rows.pop(picture_i)
        notes.append(('RETENTION_SUBJECT_PROVENANCE',
                      f'{token} folded into {owner}; source: unique subject binding', 'retention_analysis', None))
        if single:
            parts['retention_analysis'] = '\n'.join(rows)
            return notes

    # The canonical environment Subject and its source Pictures are known from
    # PromptContext, not inferred from arbitrary labels in the generated draft.
    env_number = getattr(context, 'environment_subject_number', None)
    env = f'<Subject {env_number}>'
    env_pictures = set(getattr(context, 'environment_pictures', ()))
    env_defs = definitions.get(env, [])
    env_rows = [(i, _RETAIN.match(r)) for i, r in enumerate(rows)
                if _START_LABEL.match(r) and _START_LABEL.match(r).group(1) == env]
    if len(env_defs) == 1 and len(env_rows) == 1 and env_rows[0][1] is not None:
        owner_i, owner = env_rows[0]
        owner_marker = owner.group(2)
        owned = env_pictures & set(map(int, PICTURE.findall(env_defs[0])))
        # Do not collapse shared portraits, separately declared frames or images
        # associated with another Subject, even if they are also in the env list.
        owned -= set(bindings.values())
        for number in tuple(owned):
            token = f'<Picture {number}>'
            if token in definitions or any(
                    other != env and other.startswith('<Subject ') and
                    any(token in line for line in lines)
                    for other, lines in definitions.items()):
                owned.remove(number)
        removed = set()
        additions = []
        # Do not silently hide duplicate Picture retention entries.
        row_counts = {}
        for row in rows:
            m = _START_LABEL.match(row)
            if m and m.group(1).startswith('<Picture '):
                prefix = row.split(':', 1)[0]
                for number in set(map(int, PICTURE.findall(prefix))):
                    row_counts[number] = row_counts.get(number, 0) + 1
        if owner_marker in _VISUAL:
            for i, line in enumerate(rows):
                if i == owner_i:
                    continue
                m = re.fullmatch(
                    r'\s*(<Picture [1-9]\d*>(?:(?:\s*,\s*(?:and\s+)?|\s+and\s+)<Picture [1-9]\d*>)*)'
                    r'\s*(\([^:\n]*\))?\s*:\s*([a-z_]+)\b\s*(.*)', line)
                if m is None:
                    continue
                labels, scope, marker, tail = m.groups()
                ids = set(map(int, PICTURE.findall(labels)))
                if not ids or not ids <= owned or any(row_counts[n] != 1 for n in ids):
                    continue
                # Concrete frame anchors must have their own definition; do not
                # convert a missing keyframe definition into appearance provenance.
                if re.search(r'\b(?:keyframes?|first frame|last frame|composition anchor|storyboard|shot.planning)\b',
                             (scope or '')+' '+tail, re.I):
                    continue
                reference = labels + (' '+scope if scope else '')
                if marker == owner_marker and len(ids) == 1:
                    detail = re.sub(r'^\s*[-–—]\s*', '', tail).strip()
                    if not detail:
                        continue
                    additions.append(f'For {reference}: {detail}')
                elif marker == 'assigned' and re.fullmatch(
                        r'\s*,?\s*but\s+(?:behind the camera|outside (?:the view|the frame|both frames)|off[- ]screen)'
                        r'[^\n]*', tail, re.I):
                    # Scope of the already assigned environment appearance; no
                    # separate on-screen frame is required for these assets.
                    additions.append(f'{reference} are assigned{tail if tail.startswith(",") else " "+tail}')
                else:
                    continue
                if single and skip:
                    skip -= 1
                    additions.pop()
                    continue
                removed.add(i)
                notes.append(('RETENTION_ENVIRONMENT_PROVENANCE',
                              reference+' folded into '+env+' without changing its role',
                              'retention_analysis', None))
                if single:
                    break
        if removed:
            rows[owner_i] = rows[owner_i].rstrip() + ' ' + ' '.join(additions)
            rows = [r for i, r in enumerate(rows) if i not in removed]
    if notes:
        parts['retention_analysis'] = '\n'.join(rows)
    return notes


def _with_audio_task(summary):
    """Ensure the task bracket declares the assigned audio reference."""
    summary = summary or ''
    match = re.match(r'^\s*\[(?P<body>[^\]]*)\]', summary)
    if match is None:
        return '[reference generation + audio reference] ' + summary.lstrip()
    items = [item.strip() for item in match.group('body').split('+') if item.strip()]
    if 'audio reference' in [item.casefold() for item in items]:
        return summary
    items.append('audio reference')
    return summary[:match.start('body')] + ' + '.join(items) + summary[match.end('body'):]


def _repair_audio_reference(parts, transport, notes):
    """Declare the production voice reference once, without touching the speech IR."""
    if transport.get('audio') != [PRODUCTION_AUDIO]:
        return
    token = f'<Audio {PRODUCTION_AUDIO}>'
    for key in FIELDS:
        cleaned = AUDIO_CONFLICT.sub('', parts[key])
        if cleaned != parts[key]:
            parts[key] = cleaned
            notes.append(('AUDIO_CONFLICT_REMOVED',
                          'removed a statement that contradicts the declared Audio 1 reference',
                          key, None))
    entry = re.search(rf'(?m)^\s*{re.escape(token)}[^\n]*$', parts['retention_analysis'])
    if entry is None:
        parts['retention_analysis'] = _add_once(parts['retention_analysis'], AUDIO_RETENTION)
        notes.append(('AUDIO_REFERENCE_MISSING', AUDIO_RETENTION, 'retention_analysis', None))
    elif not re.match(rf'^\s*{re.escape(token)}[^:\n]*:\s*reference\b', entry.group(0)):
        parts['retention_analysis'] = parts['retention_analysis'].replace(
            entry.group(0), AUDIO_RETENTION, 1)
        notes.append(('AUDIO_RETENTION_VALUE', AUDIO_RETENTION, 'retention_analysis', None))
    if not _has_definition(parts['subject_definitions'], token):
        parts['subject_definitions'] = _add_once(parts['subject_definitions'], AUDIO_DEFINITION)
        notes.append(('AUDIO_REFERENCE_MISSING', AUDIO_DEFINITION, 'subject_definitions', None))
    summary = _with_audio_task(parts['summary'])
    if summary != parts['summary']:
        parts['summary'] = summary
        notes.append(('TASK_TYPE_AUDIO', 'summary declares the assigned audio reference',
                      'summary', None))


def _repair_identity_pairs(text, context):
    """Compatibility wrapper around the canonical identity normalizer.

    Kept for callers of the old helper; there is only one identity algorithm.
    """
    from .identity_normalizer import normalize_identities
    normalized, report = normalize_identities(text, context)
    notes = []
    for item in report.get('repairs', []):
        field = item.get('field')
        if field == 'proxy_color':
            code = 'REFERENCE_PROXY_BINDING'
        elif field == 'picture_number':
            code = 'IDENTITY_PICTURE_MISMATCH'
        else:
            code = 'IDENTITY_SUBJECT_MISMATCH'
        notes.append((code,
                      f"{item.get('label') or item.get('entity_id')}: {field} "
                      f"{item.get('old')} -> {item.get('new')}; source: canonical identity registry",
                      item.get('section'), item.get('shot')))
    return normalized, notes


def _proxy_definition_line(section_text, proxy, context):
    """Find the definition line belonging to the proxy owner, never only by Subject."""
    from .identity_normalizer import build_identity_registry, resolve_proxy_declaration
    resolved = resolve_proxy_declaration(section_text, context, proxy['entity_id'])
    if resolved is not None:
        return resolved['line_start'], resolved['line_end']
    registry = build_identity_registry(context)
    if registry:
        # The canonical owner has no unique declaration; do not substitute a
        # different character's line by number.
        return None
    # Minimal legacy guard contexts with no entity_id/label registry keep the
    # old line lookup for appending a missing descriptive sentence only.
    subject = f"<Subject {proxy['subject']}>"
    match = re.search(rf'(?m)^\s*{re.escape(subject)}[^\n]*', section_text)
    if match is None:
        return None
    return match.start(), match.end()


def _owner_mismatches(text, spec):
    owners = spec.get('reference_owners', [])
    for owner in owners:
        label = owner.get('label', '')
        picture = owner.get('picture')
        if (not label or picture is None or
                sum(item.get('label', '').casefold() == label.casefold() for item in owners) != 1):
            continue
        pattern = re.compile(rf'(?<!\w){re.escape(label)}\s*\(\s*<Picture\s+(\d+)>\s*\)', re.I)
        for match in pattern.finditer(text):
            if text.rfind('<d>', 0, match.start()) > text.rfind('</d>', 0, match.start()):
                continue
            if int(match.group(1)) != picture:
                yield owner, match


def repair_delivery(prompt, context, *, correction_mode=False):
    """Repair exact, positive obligations only; never rewrite arbitrary prose.

    Return (text, list[(code, detail, section, shot)]). Source and H3 output are
    not conflated. Unknown/conflicting video references are not repaired by guess.
    """
    identity_notes = []
    from .identity_normalizer import normalize_identities
    prompt, identity_report = normalize_identities(prompt, context)
    for item in identity_report.get('repairs', []):
        field = item.get('field')
        if field == 'proxy_color':
            code = 'REFERENCE_PROXY_BINDING'
            detail = (f"{item.get('label') or item.get('entity_id')} "
                      f"proxy colour {item.get('old')} -> {item.get('new')}; "
                      'source: proxy registry')
        elif field == 'picture_number':
            code = 'IDENTITY_PICTURE_MISMATCH'
            detail = (f"{item.get('label') or item.get('entity_id')}: Picture "
                      f"{item.get('old')} -> {item.get('new')}; "
                      'source: canonical identity registry')
        else:
            code = 'IDENTITY_SUBJECT_MISMATCH'
            detail = (f"{item.get('label') or item.get('entity_id')}: Subject "
                      f"{item.get('old')} -> {item.get('new')}; "
                      'source: canonical identity registry')
        identity_notes.append((code, detail, item.get('section'), item.get('shot')))
    spec=_spec(context); parts=_parts(prompt)
    if not spec or parts is None:
        return prompt, []
    if correction_mode:
        matches = list(_owner_mismatches(prompt, spec))
        for owner, match in reversed(matches):
            before = match.group(1)
            after = str(owner['picture'])
            prompt = prompt[:match.start(1)] + after + prompt[match.end(1):]
            identity_notes.append(('REFERENCE_OWNER_MISMATCH',
                                   f'{owner["label"]}: Picture {before} -> Picture {after}; '
                                   f'source: entity {owner["entity_id"]}', None, None))
        parts = _parts(prompt)
    notes=identity_notes + _repair_grouped_offscreen(parts, context, spec, correction_mode=correction_mode)
    notes.extend(_repair_scoped_retention(parts, context, spec, correction_mode=correction_mode))
    if correction_mode:
        colors = {p['color'].casefold() for p in spec.get('proxies', []) if p.get('color')}
        if len(colors) > 1:
            for field in ('subject_definitions', 'summary', 'detailed_description'):
                chunks = re.split(r'(<d>.*?</d>)', parts[field], flags=re.S)
                for i in range(0, len(chunks), 2):
                    chunks[i], count = re.subn(r'\bgr(?:e|a)y proxies\b', 'coloured proxies', chunks[i], flags=re.I)
                    if count:
                        notes.append(('REFERENCE_PROXY_GENERALIZATION',
                                      'grey proxies -> coloured proxies; source: proxy registry', field, None))
                parts[field] = ''.join(chunks)
        for field, code in (('subject_definitions', 'REFERENCE_DUPLICATE_DEFINITION'),
                            ('retention_analysis', 'RETENTION_DUPLICATE_ENTRY')):
            lines = parts[field].splitlines()
            seen = set()
            kept = []
            for line in lines:
                if _START_LABEL.match(line) and line in seen:
                    notes.append((code, f'{line!r} -> removed identical duplicate; source: existing entry', field, None))
                    continue
                if _START_LABEL.match(line):
                    seen.add(line)
                kept.append(line)
            parts[field] = '\n'.join(kept)
    transport=spec['transport']; n=transport['number']
    if transport['state']=='declared' and set(map(int,VIDEO.findall(prompt))) <= {n}:
        token=f'<Video {n}>'
        # A previous unassigned prose label is not a valid numbered retention entry.
        # Repair the exact observed canonical fallback only; do not relabel unrelated video prose.
        parts['subject_definitions']=re.sub(r'(?im)^The supplied structural previs is a staging reference only',
                f'{token} is a staging reference only',parts['subject_definitions'])
        parts['summary']=re.sub(r'(?i)\bthe supplied structural previs supplies camera, blocking and edit structure only\.',
                f'{token} supplies camera, blocking and edit structure only.',parts['summary'])
        parts['retention_analysis']=re.sub(r'(?im)^Structural previs \(camera, blocking and edit structure; no numbered generation binding\):[^\n]*',
                f'{token} (camera, blocking and edit structure): fully_preserved - the assigned structural role is retained; proxy appearance is replaced.',parts['retention_analysis'])
        additions={'subject_definitions':f'{token} is the structural reference for {ROLE}.',
                   'summary':f'{token} supplies the camera, blocking and edit structure only.',
                   'retention_analysis':f'{token} (camera, blocking and edit structure): fully_preserved - the assigned structural role is retained; proxy appearance is replaced.'}
        for key,sentence in additions.items():
            exists=(re.search(rf'(?m)^\s*{re.escape(token)}[^\n:]*:\s*(fully_preserved|partially_preserved|attribute_transfer|weak_reference)\b',parts[key])
                    if key=='retention_analysis' else
                    (_has_definition(parts[key], token)
                     if key=='subject_definitions' else token in parts[key]))
            if not exists:
                parts[key]=_add_once(parts[key],sentence); notes.append(('REFERENCE_PREVIS_MISSING',sentence,key,None))
        visible_ids = {eid for guard in spec['shots']
                       for eid in (guard['visible'] + guard.get('peripheral', []))}
        for proxy in spec.get('proxies', []):
            if proxy['entity_id'] not in visible_ids:
                continue
            color = proxy['color']
            definition = _proxy_definition_line(parts['subject_definitions'], proxy, context)
            if definition is None:
                continue
            line_start, line_end = definition
            line = parts['subject_definitions'][line_start:line_end]
            # Colour belongs to the owner resolved by the canonical registry; the
            # old Subject-number-only lookup is gone.  normalize_identities above
            # already repaired every proved proxy colour.
            if color.casefold() in line.casefold() and token in line:
                continue
            if re.search(r'\b(?:black|white|grey|gray|red|orange|yellow|green|blue|purple|pink|brown)\s+proxy\b', line, re.I):
                continue
            sentence=f' The {color} proxy in {token} represents this subject; the assigned Picture defines the real appearance.'
            parts['subject_definitions']=(parts['subject_definitions'][:line_end]+sentence+
                                          parts['subject_definitions'][line_end:])
            label = proxy.get('label') or proxy['entity_id']
            notes.append(('REFERENCE_PROXY_BINDING',f'{label}{sentence}','subject_definitions',None))
        # Required structural role is active throughout the detailed sequence.
        detailed=parts['detailed_description']; first=SHOT.search(detailed)
        if first and token not in detailed:
            sentence=f'Follow {token} for the camera, framing, blocking and cuts; replace the proxy appearance.'
            parts['detailed_description']=detailed[:first.start()].rstrip()+'\n'+sentence+'\n'+detailed[first.start():]
            notes.append(('REFERENCE_PREVIS_MISSING',sentence,'detailed_description',None))
    _repair_audio_reference(parts, transport, notes)
    for sentence in _placeholder_references(spec):
        if sentence not in parts['summary']:
            parts['summary'] = parts['summary'].rstrip() + ' ' + sentence
            notes.append(('PLACEHOLDER_REFERENCE_MISSING', sentence, 'summary', None))
    body=parts['detailed_description']
    guards={s['number']:s for s in spec['shots']}
    for number,start,end in reversed(_segments(body)):
        segment=body[start:end]; original_segment=segment; guard=guards.get(number)
        if guard is None: continue
        added=[]
        for binding in guard.get('environment_bindings', ()):
            if binding['sentence'] not in segment:
                added.append(('ENVIRONMENT_BINDING_MISSING', binding['sentence']))
        if guard['cast_sentence'] and guard['cast_sentence'] not in segment:
            state, match = _cast_declaration(segment, guard)
            if correction_mode and state == 'conflict':
                original = match.group(0)
                segment = segment[:match.start()] + guard['cast_sentence'] + segment[match.end():]
                notes.append(('CAST_LOCK_CONTRADICTION', original + ' -> ' + guard['cast_sentence'],
                              'detailed_description', number))
            elif not correction_mode:
                added.append(('CAST_LOCK_MISSING',guard['cast_sentence']))
        for anchor in guard['anchors']:
            if _anchor_conflicts(segment,anchor):
                if correction_mode:
                    corrected = _repair_anchor(segment, anchor)
                    if corrected != segment:
                        notes.append(('STAGING_LOCK_CONTRADICTION',
                                      f'{segment!r} -> {corrected!r}; source: {anchor["fact_ids"]}',
                                      'detailed_description', number))
                        segment = corrected
                continue
            if not correction_mode and not _local_anchor_present(segment,anchor):
                added.append(('STAGING_LOCK_MISSING',anchor['sentence']))
        # Do not impose total silence on takes using audio reuse/reference, whose
        # audible layers are not completely modelled by the current contract.
        if transport['audio'] == [] and not AUDIO.search(prompt):
            for sentence in _speech_gap_sentences(context,number):
                if sentence not in segment:
                    added.append(('SPEECH_GAP_UNSTATED',sentence))
        if added:
            segment=_insert_guard(segment,[s for _,s in added])
            notes.extend((code,s,'detailed_description',number) for code,s in added)
        if segment != original_segment:
            body=body[:start]+segment+body[end:]
    parts['detailed_description']=body.strip()
    rebuilt=_join_parts(parts)
    # Report substitutions too, even if they required no added line.
    if rebuilt != _join_parts(_parts(prompt)) and not notes:
        notes.append(('REFERENCE_PREVIS_MISSING','Restored numbered structural reference.','subject_definitions',None))
    return (rebuilt,notes) if notes else (prompt,[])


def _check_audio_reference(parts, prompt, findings):
    """Verify the one declared production voice reference; never assign it to everyone."""
    token = f'<Audio {PRODUCTION_AUDIO}>'
    if not _has_definition(parts['subject_definitions'], token):
        findings.repairable('AUDIO_REFERENCE_MISSING',
                            f'{token} is not declared in subject_definitions',
                            'subject_definitions')
    entry = re.search(rf'(?m)^\s*{re.escape(token)}[^\n:]*:\s*(?P<value>[a-z_]+)\b',
                      parts['retention_analysis'])
    if entry is None:
        findings.repairable('AUDIO_REFERENCE_MISSING', f'{token} has no retention entry',
                            'retention_analysis')
    elif entry.group('value') != 'reference':
        findings.repairable('AUDIO_RETENTION_VALUE',
                            f'{token} must use "reference", not {entry.group("value")!r}',
                            'retention_analysis')
    if AUDIO_CONFLICT.search(prompt):
        findings.repairable('AUDIO_CONFLICT',
                            f'the prompt denies the declared {token} reference',
                            'retention_analysis')
    match = re.match(r'^\s*\[(?P<body>[^\]]*)\]', parts['summary'])
    declared = [] if match is None else [item.strip().casefold()
                                         for item in match.group('body').split('+')]
    if 'audio reference' not in declared:
        findings.repairable('TASK_TYPE_AUDIO',
                            'summary must declare "audio reference" for the assigned Audio 1',
                            'summary')


def check_delivery(prompt, context, findings):
    spec=_spec(context); parts=_parts(prompt)
    if spec is None:
        return  # legacy packet compatibility; active semantic path always receives spec
    if parts is None:
        return  # original structural gate reports this
    _check_h3_format(parts, context, spec, findings)
    for sentence in _placeholder_references(spec):
        if sentence not in parts['summary']:
            findings.repairable('PLACEHOLDER_REFERENCE_MISSING', sentence, 'summary')
    t=spec['transport']; number=t['number']; used=set(map(int,VIDEO.findall(prompt)))
    if t['state']=='unknown':
        findings.unknown('REFERENCE_TRANSPORT_UNCONFIRMED: no downstream video assignment was declared')
        if used:
            findings.critical('REFERENCE_UNDECLARED_VIDEO','Prompt uses a numbered video without a confirmed declaration')
    elif t['state']=='absent':
        if used: findings.critical('REFERENCE_UNDECLARED_VIDEO','Video explicitly absent from declared transport')
    else:
        token=f'<Video {number}>'
        if used-{number}: findings.critical('REFERENCE_UNKNOWN_VIDEO',f'Unexpected video IDs: {sorted(used-{number})}')
        for key in ('subject_definitions','summary','detailed_description'):
            exists = (_has_definition(parts[key], token)
                      if key=='subject_definitions' else token in parts[key])
            if not exists: findings.repairable('REFERENCE_PREVIS_MISSING',f'{token} missing from {key}',key)
        if not re.search(rf'(?m)^\s*{re.escape(token)}[^\n:]*:\s*(fully_preserved|partially_preserved|attribute_transfer|weak_reference)\b',parts['retention_analysis']):
            findings.repairable('REFERENCE_PREVIS_MISSING',f'{token} has no numbered retention entry','retention_analysis')
        if re.search(r'(?i)no numbered generation binding',parts['retention_analysis']):
            findings.critical('REFERENCE_CONFLICT','Retention contradicts the declared video binding','retention_analysis')
    audio_used=set(map(int,AUDIO.findall(prompt)))
    if t['audio'] is not None and audio_used-set(t['audio']):
        findings.critical('REFERENCE_UNDECLARED_AUDIO',f'Unexpected audio IDs: {sorted(audio_used-set(t["audio"]))}')
    if t.get('audio') == [PRODUCTION_AUDIO]:
        _check_audio_reference(parts, prompt, findings)
    if t['pictures'] is not None:
        used_pictures=set(map(int,PICTURE.findall(prompt)))
        if used_pictures-set(t['pictures']):
            findings.critical('REFERENCE_UNDECLARED_PICTURE',f'Unexpected Picture IDs: {sorted(used_pictures-set(t["pictures"]))}')
    if t['audio'] == [] and re.search(r'^\s*\[[^\]]*audio (?:reference|reuse)[^\]]*\]',parts['summary'],re.I):
        findings.critical('TASK_TYPE_UNASSIGNED_REFERENCE','Audio task type declared with no audio input','summary')
    # Required subject definitions and retention entries. Only require entities
    # actually referenced in output or explicitly locked by the visible-cast guard.
    used_subjects={int(x) for x in re.findall(r'<Subject\s+(\d+)>', '\n'.join(parts.values()))}
    for guard in spec['shots']:
        used_subjects.update(map(int,re.findall(r'<Subject\s+(\d+)>',guard['cast_sentence'] or '')))
    for number in sorted(used_subjects):
        token=f'<Subject {number}>'
        if not re.search(rf'(?m)^[ \t]*{re.escape(token)}[ \t]*\S',parts['subject_definitions']):
            findings.critical('REFERENCE_SUBJECT_DEFINITION_MISSING',f'{token} lacks an actual definition','subject_definitions')
        if not re.search(rf'(?m)^\s*{re.escape(token)}[^\n:]*:\s*(fully_preserved|partially_preserved|attribute_transfer|weak_reference)\b',parts['retention_analysis']):
            findings.critical('RETENTION_SUBJECT_MISSING',f'{token} lacks a numbered retention entry','retention_analysis')
    bindings={s.subject_number:s.picture_number for s in context.subjects}
    for owner, match in _owner_mismatches(prompt, spec):
        findings.critical('REFERENCE_OWNER_MISMATCH',
                          f'{owner["label"]} has Picture {match.group(1)}, expected Picture {owner["picture"]}')
    for a,b in re.findall(r'\(\s*<Subject\s+(\d+)>\s*,\s*<Picture\s+(\d+)>\s*\)',prompt):
        if int(a) in bindings and bindings[int(a)] is not None and bindings[int(a)]!=int(b):
            findings.critical('IDENTITY_PICTURE_MISMATCH',f'<Subject {a}> is not <Picture {b}>')
    from .identity_normalizer import find_proxy_color_mismatches
    for item in find_proxy_color_mismatches(prompt, context):
        findings.repairable('REFERENCE_PROXY_BINDING', item['detail'],
                            item.get('section'), item.get('shot'))
    proxy_colors = {p['color'].casefold() for p in spec.get('proxies', []) if p.get('color')}
    if len(proxy_colors) > 1:
        for field in ('subject_definitions', 'summary', 'detailed_description'):
            prose = re.sub(r'<d>.*?</d>', '', parts[field], flags=re.S)
            if re.search(r'\bgr(?:e|a)y proxies\b', prose, re.I):
                findings.repairable('REFERENCE_PROXY_GENERALIZATION',
                                    'grey proxies conflicts with the assigned proxy colors', field)
    # Character count: exact generated guard is checked, free prose remains unverified.
    body=parts['detailed_description']; guards={s['number']:s for s in spec['shots']}
    for num,start,end in _segments(body):
        g=guards.get(num)
        if not g: continue
        segment=body[start:end]
        for binding in g.get('environment_bindings', ()):
            if binding['sentence'] not in segment:
                findings.repairable('ENVIRONMENT_BINDING_MISSING', binding['sentence'],
                                    'detailed_description', num)
        if g['cast_scope'] == 'opening':
            findings.unknown(f'CAST_TIMELINE_UNVERIFIED: [Shot {num}] exact opening set only; later states remain semantic')
        if not g['cast_sentence']:
            if g.get('peripheral'):
                findings.note(f'PERIPHERAL_CAST: [Shot {num}] selected peripheral cast is not an exclusive raster count')
            else:
                findings.unknown(f'CAST_UNVERIFIED: [Shot {num}] insufficient raster evidence for exact count')
        elif g['cast_sentence'] not in segment:
            state, match = _cast_declaration(segment, g)
            if state == 'conflict':
                findings.critical('CAST_LOCK_CONTRADICTION',
                                  f'Expected protected cast: {g["cast_sentence"]}; found {match.group(0)}',
                                  'detailed_description', num)
            elif state == 'unknown':
                findings.unknown(f'CAST_UNVERIFIED: [Shot {num}] no recognizable declaration for the protected scope')
        else:
            # Detect conflicting canonical count declarations, not arbitrary paraphrases.
            expected=len(g['visible'])
            for match in re.finditer(r'\bExactly (\d+) (?:characters?|people|person) (?:is|are) visible (throughout this shot|at the opening of this shot)\b',segment):
                same_scope=(match.group(2).startswith('throughout') and g['cast_scope']=='whole_shot') or match.group(2).startswith('at the opening')
                if same_scope and (int(match.group(1)) < expected or (not g.get('peripheral') and int(match.group(1)) != expected)):
                    findings.critical('CAST_LOCK_CONTRADICTION',f'Expected {expected}, found {match.group(1)}','detailed_description',num)
        for a in g['anchors']:
            conflicts = _anchor_conflicts(segment,a)
            for conflict in conflicts:
                # Explicit side/end mismatches are contradictions; room-centre
                # phrase alone is ambiguous without global coordinate proof.
                if conflict.startswith('room-centre'):
                    findings.unknown(f'STAGING_CONFLICT_UNVERIFIED: [Shot {num}] {conflict}; source {a["fact_ids"]}')
                else:
                    findings.critical('STAGING_LOCK_CONTRADICTION',conflict+'; source '+','.join(a['fact_ids']),'detailed_description',num)
            if not conflicts and not _local_anchor_present(segment,a):
                findings.unknown(f'STAGING_UNVERIFIED: [Shot {num}] station wording cannot be confirmed; source '+','.join(a['fact_ids']))
        if t['audio'] == [] and not AUDIO.search(prompt):
            for sentence in _speech_gap_sentences(context,num):
                if sentence not in segment:
                    findings.repairable('SPEECH_GAP_UNSTATED',sentence,'detailed_description',num)
    nwords=len(parts['detailed_description'].split())
    if nwords>500: findings.note(f'LENGTH_ADVISORY: detailed_description {nwords} words; guide normally 350–500 for generation, not a hard cap; do not truncate required facts.')
    if context.speech and min(e.start_s for e in context.speech)==0:
        findings.note('SOURCE_SPEECH_START_ZERO: upstream storyboard authorizes frame-zero speech; do not retime in H3 compiler.')
    findings.unknown('SPATIAL_SEMANTICS_UNVERIFIED: exact guards do not prove all free-prose relations or generated video')
    findings.unknown('MEDIA_ROUTING_UNVERIFIED: declared reference numbering is not independent proof of H3 wiring')
    if t['pictures'] is None:
        findings.unknown('PICTURE_TRANSPORT_UNVERIFIED: actual image ordinals were not declared')
    if t['audio'] is None or AUDIO.search(prompt):
        findings.unknown('AUDIO_TRANSPORT_UNVERIFIED: current packet does not establish physical audio routing or roles')

# Ref2VA syntax: the fixed vocabulary from the official full-reference guide.
_VISUAL = frozenset(('fully_preserved','partially_preserved','attribute_transfer','weak_reference'))
_AUDIO = frozenset(('fully_copy','partially_copy','reference','weak_reference'))
_TASKS = frozenset(('reference generation','keyframe completion','video editing',
                    'video continuation','audio reuse','audio reference'))
_LABEL = re.compile(r'<(Subject|Picture|Video|Audio) ([1-9]\d*)>')
_START_LABEL = re.compile(r'^\s*(<(?:Subject|Picture|Video|Audio) [1-9]\d*>)')
_RETAIN = re.compile(r'^\s*(<(?:Subject|Picture|Video|Audio) [1-9]\d*>)[^:\n]*:\s*([a-z_]+)\b')
_TOKEN = re.compile(r'<[^<>\n]*>')


def _check_h3_format(parts, context, spec, findings):
    """Strict grammar and declared role checks; not an English semantic parser."""
    definitions = {}
    retention = {}
    for line in parts['subject_definitions'].splitlines():
        match = _START_LABEL.match(line)
        if match:
            definitions.setdefault(match.group(1), []).append(line)
    for label, lines in definitions.items():
        if len(lines) != 1:
            findings.critical('REFERENCE_DUPLICATE_DEFINITION',label+' has multiple definition lines','subject_definitions')
    for line in parts['retention_analysis'].splitlines():
        if not line.strip():
            continue
        match = _RETAIN.match(line)
        if match is None:
            # Known historical unnamed structural entry is repairable by the
            # reference guard only with an explicit transport declaration.
            if (spec['transport']['state']=='declared' and
                line.startswith('Structural previs (camera, blocking and edit structure; no numbered generation binding):')):
                continue
            if not definitions and line.strip() in ('N/A','No independent reference role is assigned.'):
                continue
            findings.critical('RETENTION_INVALID_ENTRY',line,'retention_analysis')
            continue
        label, marker = match.groups()
        allowed = _AUDIO if label.startswith('<Audio ') else _VISUAL
        if marker not in allowed:
            findings.critical('RETENTION_VALUE',label+' has invalid marker '+marker,'retention_analysis')
        retention.setdefault(label,[]).append(line)
    for label, lines in retention.items():
        if len(lines)!=1:
            findings.critical('RETENTION_DUPLICATE_ENTRY',label+' has multiple retention entries','retention_analysis')
        if label not in definitions:
            findings.critical('RETENTION_UNDEFINED_LABEL',label+' has no independent reference definition','retention_analysis')
    for label in definitions:
        if label not in retention:
            # A missing known structural-video entry is handled by the repair path.
            if label == f"<Video {spec['transport']['number']}>" and spec['transport']['state']=='declared':
                continue
            findings.critical('RETENTION_MISSING_ENTRY',label+' has no retention entry','retention_analysis')
    prefix=re.match(r'^\s*\[([^\]]+)\]',parts['summary'])
    if prefix:
        task=[v.strip() for v in prefix.group(1).split('+')]
        if len(set(task))!=len(task):
            findings.critical('TASK_TYPE_DUPLICATE','duplicate task type','summary')
        if any(v not in _TASKS for v in task):
            findings.critical('TASK_TYPE_INVALID_VOCABULARY','task prefix must use the exact H3 markers','summary')
        if spec['transport']['state']=='declared':
            if 'reference generation' not in task or set(task)&{'video editing','video continuation'}:
                findings.critical('TASK_TYPE_STRUCTURAL_ROLE','a structural previs for this Ref2VA contract is generation guidance, not an edited or continued source','summary')
    known_labels = set(definitions)
    # Pictures/Videos cited solely as appearance provenance need no standalone entry.
    provenance = {m.group(0) for m in _LABEL.finditer(parts['subject_definitions'])}
    for key in FIELDS:
        text=parts[key]
        # Do not mistake authored dialogue or literal on-screen text for tags;
        # the dialogue validator separately proves that the <d> content is exact.
        clean=re.sub(r'<d>.*?</d>','',text,flags=re.S)
        for match in _TOKEN.finditer(clean):
            token=match.group(0)
            if token not in ('<d>','</d>','<scenetrans>','<cutoff>') and not _LABEL.fullmatch(token):
                findings.critical('DOCUMENT_UNKNOWN_H3_TAG',f'unsupported token {token}',key)
        for match in _LABEL.finditer(clean):
            label=match.group(0)
            if key=='subject_definitions':
                continue
            if label.startswith('<Subject ') or label.startswith('<Audio '):
                declared=label in known_labels
            else:
                declared=label in provenance
            if not declared:
                if label==f"<Video {spec['transport']['number']}>" and spec['transport']['state']=='declared':
                    continue
                findings.critical('REFERENCE_LABEL_NOT_DEFINED',label+' is used without its definition/provenance',key)
        if key!='detailed_description' and ('<d>' in text or '</d>' in text or '<scenetrans>' in text or '<cutoff>' in text):
            findings.critical('DOCUMENT_TAG_OUTSIDE_DESCRIPTION','dialogue/continuity token outside detailed_description',key)
    d=parts['detailed_description']
    depth=0
    for m in re.finditer(r'</?d>',d):
        depth += 1 if m.group(0)=='<d>' else -1
        if depth not in (0,1):
            findings.critical('SPEECH_TAG_NESTING','unbalanced or nested dialogue tags','detailed_description')
            break
    if depth:
        findings.critical('SPEECH_TAG_NESTING','unbalanced dialogue tags','detailed_description')
    for m in re.finditer(r'<d>(.*?)</d>',d,re.S):
        if not re.match(r'^\[[^\]\n]+\]\s+\S',m.group(1)):
            findings.critical('SPEECH_TAG_FORMAT','dialogue must begin with a language label and words','detailed_description')
        canonical = any(getattr(event, 'language', None) is not None and
                        getattr(event, 'text', None) is not None and
                        m.group(1).strip() == f'[{event.language}] {event.text}'.strip()
                        for event in context.speech)
        if not canonical and not re.search(r'[.!?]\s*$',m.group(1)) and '<cutoff>' not in d:
            # Never silently change protected authored dialogue punctuation.
            findings.critical('SPEECH_SOURCE_PUNCTUATION','complete dialogue must end in basic punctuation; correct the source contract if necessary','detailed_description')
    if spec['transport']['audio']==[]:
        crossing = sum(1 for shot in context.shots[1:]
                       if any(e.start_s<shot.start_s<e.end_s for e in context.speech))
        # No independent reused soundtrack in this profile. A pair per crossing
        # cut is the existing project speech convention, not a generic audio rule.
        if d.count('<scenetrans>')<2*crossing:
            findings.critical('SPEECH_SCENETRANS_MISSING','one or more speech-crossing cuts lack the required marker pair','detailed_description')
        if '<cutoff>' in d:
            ending=[e for e in context.speech if context.duration_s is not None and e.end_s==context.duration_s]
            if not ending:
                findings.critical('SPEECH_CUTOFF_UNPROVEN','no speech event reaches the take end','detailed_description')
            else:
                findings.unknown('SPEECH_CUTOFF_UNVERIFIED: source does not encode whether ending speech is truncated')
    # Match the author's words in non-dialogue sections only for exact repetition,
    # not semantic equivalents or audio information legitimately referenced there.
    for event in context.speech:
        if len(event.text.split())<3:
            continue
        phrase=' '.join(event.text.split()).casefold()
        for key in ('overall_soundscape','non_diegetic_music'):
            if phrase in ' '.join(parts[key].split()).casefold():
                findings.critical('SPEECH_DUPLICATED_OUTSIDE_DESCRIPTION',event.event_id+' repeated verbatim',key)
