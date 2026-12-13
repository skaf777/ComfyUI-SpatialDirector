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
    """A single declared assignment, not a media input. Blank means unknown."""
    data = json.loads(text) if text and text.strip() else {}
    if not isinstance(data, dict) or set(data) - {'previs', 'pictures', 'audio'}:
        raise ValueError('REFERENCE TRANSPORT: expected an object with previs, pictures, audio')
    n = data.get('previs', -1)
    if type(n) is not int or n < -1:
        raise ValueError('previs must be -1 (unknown), 0 (absent), or a positive ordinal')
    old = card.video_number
    if old is not None and n >= 0 and old != n:
        raise ValueError(f'PREVIS_BINDING_CONFLICT: RCS declares {old}, Director Input declares {n}')
    if n > 0:
        result = {'state': 'declared', 'number': n, 'source': 'director_input', 'role': ROLE}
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
                any(type(v) is not int or v < 1 or (key == 'pictures' and v > 9) for v in values) or
                len(set(values)) != len(values)):
            raise ValueError(f'REFERENCE TRANSPORT: invalid or duplicate {key} ordinal')
        result[key] = sorted(values) if values is not None else None
    if result['pictures'] is not None:
        expected = {x.picture_number for x in card.identities if x.picture_number is not None}
        expected.update(map(int, PICTURE.findall(card.environment_text or '')))
        environment = getattr(card, 'environment', None)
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
    if transport['state'] == 'declared' and transport['source'] in ('director_input', 'storyboard_declaration'):
        n = transport['number']
        origin = 'DIRECTOR_INPUT' if transport['source'] == 'director_input' else 'STORYBOARD_DECLARATION'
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
                  and re.search(r'\bVISIBILITY_SCOPE\s*\|', r.text)]
        moves = [f for f in registry.in_shot(sid) if _enum(f.predicate) == 'visibility_change'
                 and f.subject_id in chars]
        scope = scopes[0] if len(scopes)==1 else None
        exact = False
        union = None
        if scope is not None and 'sampled_states_missing=' not in scope.text:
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
                      'visibility_fact_ids':[f.fact_id for f in fs], 'anchors':anchors})
        if peripheral:
            shots[-1]['peripheral'] = peripheral
    return {'schema':'spatialdirector.h3_delivery/1','transport':transport,
            **speech_spec(registry, card),
            'shots':shots,'proxies':proxies}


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
        if not re.search(rf'\b{side}(?:ern)?(?:\s+long)?\s+side\b', lower):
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
            side = re.search(r'\b(north|south|east|west)(?:ern)?(?:\s+long)?\s+side\s+of\b', lower)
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


def _insert_guard(segment, sentences):
    """Do not insert after continuity markers or inside a dialogue tag."""
    suffix = re.search(r'(?:\s*<scenetrans>\s*)+$', segment)
    point = suffix.start() if suffix else len(segment.rstrip())
    return segment[:point].rstrip()+'\n'+' '.join(sentences)+'\n\n'+segment[point:].lstrip()


def _repair_grouped_offscreen(parts, context, spec):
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
                set(ids) & visible):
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


def _repair_scoped_retention(parts, context, spec):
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
                or {int(n) for n in PICTURE.findall(definitions[label][0])} != {picture}
                or set(map(int, PICTURE.findall(scope))) - {picture}
                or sum(bool(_START_LABEL.match(r) and _START_LABEL.match(r).group(1) == label)
                       for r in rows) != 1):
            continue
        if not (re.search(r'\b(?:outside (?:the|both) frames?|off[- ]screen|out of frame)\b', detail, re.I)
                and re.search(r'\bno on[- ]screen retention applies\b', detail, re.I)):
            continue
        rows[i] = f'{label}: weak_reference - assigned identity reference only; {detail}'
        notes.append(('RETENTION_OFFSCREEN_ROLE', label+' normalized explicit off-screen identity role',
                      'retention_analysis', None))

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
                removed.add(i)
                notes.append(('RETENTION_ENVIRONMENT_PROVENANCE',
                              reference+' folded into '+env+' without changing its role',
                              'retention_analysis', None))
        if removed:
            rows[owner_i] = rows[owner_i].rstrip() + ' ' + ' '.join(additions)
            rows = [r for i, r in enumerate(rows) if i not in removed]
    if notes:
        parts['retention_analysis'] = '\n'.join(rows)
    return notes


def repair_delivery(prompt, context):
    """Repair exact, positive obligations only; never rewrite arbitrary prose.

    Return (text, list[(code, detail, section, shot)]). Source and H3 output are
    not conflated. Unknown/conflicting video references are not repaired by guess.
    """
    spec=_spec(context); parts=_parts(prompt)
    if not spec or parts is None:
        return prompt, []
    notes=_repair_grouped_offscreen(parts, context, spec)
    notes.extend(_repair_scoped_retention(parts, context, spec))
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
            subject = f"<Subject {proxy['subject']}>"
            color = proxy['color']
            definition = re.search(rf'(?m)^\s*{re.escape(subject)}[^\n]*', parts['subject_definitions'])
            if definition is None:
                continue
            line = definition.group(0)
            if color.casefold() in line.casefold() and token in line:
                continue
            sentence=f' The {color} proxy in {token} represents this subject; the assigned Picture defines the real appearance.'
            parts['subject_definitions']=(parts['subject_definitions'][:definition.end()]+sentence+
                                          parts['subject_definitions'][definition.end():])
            notes.append(('REFERENCE_PROXY_BINDING',subject+sentence,'subject_definitions',None))
        # Required structural role is active throughout the detailed sequence.
        detailed=parts['detailed_description']; first=SHOT.search(detailed)
        if first and token not in detailed:
            sentence=f'Follow {token} for the camera, framing, blocking and cuts; replace the proxy appearance.'
            parts['detailed_description']=detailed[:first.start()].rstrip()+'\n'+sentence+'\n'+detailed[first.start():]
            notes.append(('REFERENCE_PREVIS_MISSING',sentence,'detailed_description',None))
    body=parts['detailed_description']
    guards={s['number']:s for s in spec['shots']}
    for number,start,end in reversed(_segments(body)):
        segment=body[start:end]; guard=guards.get(number)
        if guard is None: continue
        added=[]
        if guard['cast_sentence'] and guard['cast_sentence'] not in segment:
            added.append(('CAST_LOCK_MISSING',guard['cast_sentence']))
        for anchor in guard['anchors']:
            if _anchor_conflicts(segment,anchor):
                continue
            if not _local_anchor_present(segment,anchor):
                added.append(('STAGING_LOCK_MISSING',anchor['sentence']))
        # Do not impose total silence on takes using audio reuse/reference, whose
        # audible layers are not completely modelled by the current contract.
        if transport['audio'] == [] and not AUDIO.search(prompt):
            for sentence in _speech_gap_sentences(context,number):
                if sentence not in segment:
                    added.append(('SPEECH_GAP_UNSTATED',sentence))
        if added:
            segment=_insert_guard(segment,[s for _,s in added])
            body=body[:start]+segment+body[end:]
            notes.extend((code,s,'detailed_description',number) for code,s in added)
    parts['detailed_description']=body.strip()
    rebuilt=_join_parts(parts)
    # Report substitutions too, even if they required no added line.
    if rebuilt != _join_parts(_parts(prompt)) and not notes:
        notes.append(('REFERENCE_PREVIS_MISSING','Restored numbered structural reference.','subject_definitions',None))
    return (rebuilt,notes) if notes else (prompt,[])


def check_delivery(prompt, context, findings):
    spec=_spec(context); parts=_parts(prompt)
    if spec is None:
        return  # legacy packet compatibility; active semantic path always receives spec
    if parts is None:
        return  # original structural gate reports this
    _check_h3_format(parts, context, spec, findings)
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
    for a,b in re.findall(r'\(\s*<Subject\s+(\d+)>\s*,\s*<Picture\s+(\d+)>\s*\)',prompt):
        if int(a) in bindings and bindings[int(a)] is not None and bindings[int(a)]!=int(b):
            findings.critical('IDENTITY_PICTURE_MISMATCH',f'<Subject {a}> is not <Picture {b}>')
    # Character count: exact generated guard is checked, free prose remains unverified.
    body=parts['detailed_description']; guards={s['number']:s for s in spec['shots']}
    for num,start,end in _segments(body):
        g=guards.get(num)
        if not g: continue
        segment=body[start:end]
        if g['cast_scope'] == 'opening':
            findings.unknown(f'CAST_TIMELINE_UNVERIFIED: [Shot {num}] exact opening set only; later states remain semantic')
        if not g['cast_sentence']:
            if g.get('peripheral'):
                findings.note(f'PERIPHERAL_CAST: [Shot {num}] selected peripheral cast is not an exclusive raster count')
            else:
                findings.unknown(f'CAST_UNVERIFIED: [Shot {num}] insufficient raster evidence for exact count')
        elif g['cast_sentence'] not in segment:
            findings.repairable('CAST_LOCK_MISSING',g['cast_sentence'],'detailed_description',num)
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
                findings.repairable('STAGING_LOCK_MISSING',a['sentence']+' Source: '+','.join(a['fact_ids']),'detailed_description',num)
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
        if not re.search(r'[.!?]\s*$',m.group(1)) and '<cutoff>' not in d:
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
