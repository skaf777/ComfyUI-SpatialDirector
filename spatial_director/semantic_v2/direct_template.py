"""DIRECT TEMPLATE: pure geometry -> English text. No LLM, ComfyUI or legacy planner.
Integrate as the ON branch only. This module deliberately never reads author_text.
Names and validated through-opening relations are optional adapters supplied by the existing code.
"""
from collections import defaultdict
import re


def num(x):
    return f'{float(x):.2f}'.rstrip('0').rstrip('.')


def tc(t):
    ms = round(float(t) * 1000)
    return f'{ms//60000:02d}:{(ms//1000)%60:02d}.{ms%1000:03d}'


def visibility_state(f):
    if f is None:
        return 'UNKNOWN'
    v = f['value']
    return {'raster_visible': 'VISIBLE', 'proxy_visible': 'APPROX',
            'outside_frame': 'OUTSIDE', 'behind_camera': 'BEHIND',
            'occluded': 'OCCLUDED'}.get(v.get('basis'),
                'NEAR_CLIP' if v.get('projection_status') == 'near_clip' else 'UNKNOWN')


class DirectTemplate:
    def __init__(self, payload, names=None, opening_links=None, subject_ids=None):
        if payload['schema'] not in ('spatialdirector.semantic_facts/2.0', 'spatialdirector.semantic_facts/2.1'):
            raise ValueError('Unsupported DIRECT TEMPLATE schema')
        self.r = payload['registry']
        self.entities = {e['source_id']: e for e in self.r['entities'] if e.get('present', True)}
        self.shots = sorted(self.r['shots'], key=lambda s: s['index'])
        self.names = names or {}  # existing resolved labels, not generated geometry
        self.subject_ids = subject_ids or {}  # existing entity_id -> stable integer Subject ID
        self.opening_links = opening_links or {}  # shot_id -> [(opening_id, [visible target ids])]
        self.index = defaultdict(list)
        self.used = set()
        self.diagnostics = []
        for f in self.r['facts']:
            self.index[f['shot_id'], f['subject_id'], f['predicate']].append(f)
        self.characters = [i for i, e in self.entities.items() if e['kind'] == 'character']

    def label(self, i):
        e = self.entities[i]
        return self.names.get(i, e['label'])

    def ref(self, i):
        e = self.entities[i]
        refs = []
        if i in self.subject_ids:
            refs.append(f"<Subject {self.subject_ids[i]}>")
        if e.get('picture'):
            refs.append(f"<Picture {e['picture']}>")
        return self.label(i) + (" (" + ", ".join(refs) + ")" if refs else "")

    def rows(self, sid, eid, pred):
        return self.index.get((sid, eid, pred), [])

    def one(self, sid, eid, pred, *, obj=None, relation=None, at=None):
        fs = self.rows(sid, eid, pred)
        fs = [f for f in fs if (obj is None or f['object_id'] == obj)
              and (relation is None or f['value'].get('relation') == relation)
              and (at is None or f['start_s'] == at)]
        if not fs:
            return None
        if any(f['value'] != fs[0]['value'] for f in fs[1:]):
            raise ValueError(f'Conflicting {pred}: {[f["fact_id"] for f in fs]}')
        self.used.update(f['fact_id'] for f in fs)
        return fs[0]['value']

    def values(self, sid, eid, pred, relation):
        result = []
        for f in self.rows(sid, eid, pred):
            if f['value'].get('relation') == relation:
                if f['value'] not in result:
                    result.append(f['value'])
                self.used.add(f['fact_id'])
        return result

    def state(self, sid, eid, at):
        # Do not use category O or peripheral_category as evidence of absence.
        fs = [f for f in self.rows(sid, eid, 'visibility') if f['start_s'] == at]
        self.one(sid, eid, 'visibility', at=at)
        return visibility_state(fs[0] if fs else None)

    def world(self):
        out = []
        if self.r.get('scene_type') == 'SURFACE':
            out.append('The surface is the world plane Y=0 m.')
        elif self.r.get('scene_type') == 'SPACE':
            out.append('Positions use world coordinates.')
        for i in self.characters:
            s = self.one(None, i, 'relative_position', relation='station')
            o = self.one(None, i, 'body_orientation')
            parts = []
            if s:
                parent = s['parent_id']
                if s.get('side_world'):
                    p = f"stands along the {s['side_world']} side of {self.label(parent)}"
                    if s.get('end'):
                        p += f", near its {s['end']} end"
                    d = self.one(None, i, 'distance', obj=parent)
                    if d and d['measurement'] == 'base_point_to_footprint':
                        p += f", {num(d['distance_m'])} m from its footprint edge"
                    parts.append(p)
            if not parts:
                p = self.one(None, i, 'physical_position')
                if p:
                    parts.append(f"stands at scene coordinates x={num(p['x_m'])} m, z={num(p['z_m'])} m")
            if o and o.get('body_direction'):
                parts.append(f"faces {o['body_direction']} with the torso")
            if parts:
                out.append(self.ref(i) + ' ' + ', and '.join(parts) + '.')
            for f in self.rows(None, i, 'relative_position'):
                v = f['value']
                if v['relation'] == 'wall_relation' and v.get('distance_to_end_m') is not None:
                    side = {'ahead': 'ahead of', 'behind': 'behind', 'anatomical_left': 'to the anatomical left of', 'anatomical_right': 'to the anatomical right of'}.get(v['vertical_relation'])
                    if not side:
                        continue
                    out.append(f"{self.ref(v['parent_id'])} is {num(v['distance_to_end_m'])} m {side} {self.label(i)}.")
                    self.used.add(f['fact_id'])
        # Furniture and objects: translate declared support/near-wall relations, not bbox containment.
        for i, e in self.entities.items():
            if e['kind'] == 'character':
                continue
            supports = self.values(None, i, 'support', 'supported_on_top')
            walls = self.values(None, i, 'relative_position', 'near_wall')
            for s in supports:
                parent = s['parent_id']
                p = self.one(None, i, 'physical_position')
                q = self.one(None, parent, 'physical_position')
                suffix = ''
                if p and q:
                    # Pure subtraction of the already-resolved proxy centres, not a new spatial solver.
                    # Retain coordinate-axis labels rather than assuming a compass convention.
                    suffix = f", with proxy-centre offsets Δx={num(p['x_m']-q['x_m'])} m and Δz={num(p['z_m']-q['z_m'])} m from its centre"
                out.append(f"{self.ref(i)} is supported on top of {self.label(parent)}{suffix}.")
            if walls:
                out.append(f"{self.ref(i)} is near {', '.join(self.ref(w['parent_id']) for w in walls)}.")
            if supports or walls:
                pass
            elif e['kind'] == 'placeholder':
                # Only a declared marker, not a physical wall or visible surface.
                p = self.one(None, i, 'physical_position')
                if p:
                    out.append(f"{self.ref(i)} is a scene marker at x={num(p['x_m'])} m, z={num(p['z_m'])} m, with a {num(p['width_m'])} m wide proxy.")
            else:
                p = self.one(None, i, 'physical_position')
                if p:
                    out.append(f"{self.ref(i)} is at scene coordinates x={num(p['x_m'])} m, y={num(p['y_m'])} m, z={num(p['z_m'])} m (proxy centre).")
            # A geometric containment relation is not proof of literal furniture contents.
            for c in self.values(None, i, 'containment', 'inside_bounds'):
                out.append(f"The proxy bounds of {self.label(i)} lie within the proxy bounds of {self.label(c['parent_id'])}.")
            # Dimensions for station/support parents, without treating proxy height as real appearance.
            if any(f['value'].get('parent_id') == i for c in self.characters
                   for f in self.rows(None, c, 'relative_position') if f['value']['relation'] == 'station'):
                p = self.one(None, i, 'physical_position')
                if p:
                    out.append(f"{self.label(i)} has a {num(p['width_m'])} m by {num(p['depth_m'])} m footprint, {num(p['height_m'])} m high.")
                o = self.one(None, i, 'body_orientation')
                if o and o.get('body_direction'):
                    axis = {'east': 'east–west', 'west': 'east–west', 'north': 'north–south', 'south': 'north–south'}.get(o['body_direction'])
                    if axis:
                        out.append(f"The long axis of {self.label(i)} runs {axis}.")
        return '\n'.join(out)

    def camera(self, sid, at):
        v = self.one(sid, 'camera', 'camera_relation', at=at)
        if not v:
            raise ValueError(f'Missing camera_relation {sid}')
        scene_type = self.r.get('scene_type', 'INTERIOR')
        reference = ('in world coordinates (Y)' if scene_type == 'SPACE' else
                     'relative to surface Y=0' if scene_type == 'SURFACE' else 'above the floor')
        p = f"The camera is {num(v['y_m'])} m {reference}"
        if v.get('anchor_id') in self.entities:
            p += f", beside {self.label(v['anchor_id'])}"
            if v.get('anchor_side'):
                p += f", on its {v['anchor_side']} side"
            if v.get('anchor_end'):
                p += f", near its {v['anchor_end']} end"
            if v.get('anchor_distance_m') is not None:
                p += f", {num(v['anchor_distance_m'])} m from it"
        p += f", looking {v['direction_world']} with a vertical field of view of {num(v['fov_y_deg'])}°"
        p += '.'
        if v.get('anchor_id') in self.entities and v.get('axis_relation') in ('along', 'across', 'diagonal'):
            relation = {'along': 'along', 'across': 'across', 'diagonal': 'diagonally to'}[v['axis_relation']]
            p += f" The view runs {relation} the long axis of {self.label(v['anchor_id'])}."
        return p

    def visible_entity(self, sid, i, at, state):
        b = self.one(sid, i, 'screen_bounds', at=at)
        if not b:
            return f"{self.ref(i)} is {'approximately ' if state == 'APPROX' else ''}visible."
        # Screen bounds are normalized fractions, NOT width/height sizes.
        x = f"{num(100*b['x_min'])}–{num(100*b['x_max'])}%"
        y = f"{num(100*b['y_min'])}–{num(100*b['y_max'])}%"
        p = self.ref(i)
        v = self.one(sid, i, 'camera_view', at=at)
        if v:
            p += f" is seen in a {v['view_type']} view"
            if (v.get('camera_side') or '').startswith('anatomical'):
                p += f" from the subject's {v['camera_side']}"
            direction = v.get('body_screen_direction')
            if direction in ('screen-left', 'screen-right'):
                p += f", torso angled toward {direction}"
            elif direction:
                p += f", torso direction {direction}"
            p += ', and'
        else:
            p += ' is'
        p += f" {'approximately ' if state == 'APPROX' else ''}visible within {x} of frame width"
        if self.entities[i]['kind'] != 'wall':
            p += f" and {y} of frame height"
        else:
            # Visible wall span, not full projected wall or confirmed room topology.
            return p + '.'
        d = self.one(sid, i, 'depth', at=at)
        if d and d.get('centre_m') is not None:
            p += f", {'approx. ' if state == 'APPROX' else ''}{num(d['centre_m'])} m along the camera depth axis"
        c = self.one(sid, i, 'crop', at=at)
        if c and c.get('edges'):
            p += ', cropped at the ' + ' and '.join(c['edges']) + ' edge(s)'
        o = self.one(sid, i, 'occlusion', at=at)
        if o and o['relation'] == 'partly_occluded':
            ids = [a for a in o['occluder_ids'] if a in self.entities]
            if ids:
                p += ', partly obscured by ' + ', '.join(self.label(a) for a in ids)
        return p + '.'

    def events(self, sid):
        out = []
        fs = [f for (s, i, p), rows in self.index.items() if s == sid and p in
              ('camera_move', 'visibility_change', 'scale_change') for f in rows]
        for f in sorted(fs, key=lambda a: (a['start_s'], a['fact_id'])):
            v = f['value']; p = f['predicate']; i = f['subject_id']
            if v.get('cause') != 'camera':
                # Do not silently drop unsupported actor/object movement.
                self.diagnostics.append({'fact_id': f['fact_id'], 'reason': 'non-camera event requires existing motion/author adapter'})
                continue
            if p == 'camera_move':
                a = f"From {tc(f['start_s'])} to {tc(f['end_s'])}"
                if v.get('distance_m', 0) and v.get('toward'):
                    out.append(f"{a}, the camera moves {num(v['distance_m'])} m toward {v['toward']}.")
                m = re.fullmatch(r'FOV\s+([0-9.]+)\s+to\s+([0-9.]+)\s+degrees', v.get('detail') or '')
                if m:
                    x, y = map(float, m.groups())
                    if x != y:
                        out.append(f"{a}, the vertical field of view {'narrows' if y<x else 'widens'} from {num(x)}° to {num(y)}°.")
                elif v.get('detail'):
                    out.append(f"{a}, {v['detail']}.")
                self.used.add(f['fact_id'])
            elif p == 'scale_change':
                out.append(f"By {tc(v['at_s'])}, the moving camera changes {self.label(i)}'s visible frame height from {v['before']} to {v['after']}.")
                self.used.add(f['fact_id'])
            elif p == 'visibility_change':
                pair = (v['before'], v['after'])
                # A confirmed visible -> outside event does not imply visible at the initial frame.
                if f['certainty'] not in ('raster_confirmed', 'proxy_confirmed'):
                    continue
                if pair == ('VISIBLE', 'OUTSIDE'):
                    msg = f"camera movement takes {self.label(i)} out of frame"
                    if v.get('detail') in ('left','right','top','bottom','lower-right','lower-left','upper-right','upper-left'):
                        msg += f" at the {v['detail']} edge"
                elif pair[1] == 'VISIBLE' and pair[0] in ('OUTSIDE','OCCLUDED','BEHIND','NEAR_CLIP'):
                    msg = f"camera movement brings {self.label(i)} into view"
                elif pair == ('VISIBLE', 'OCCLUDED'):
                    msg = f"the changing viewpoint hides {self.label(i)} from view"
                elif pair == ('VISIBLE','BEHIND'):
                    msg = f"the changing viewpoint leaves {self.label(i)} behind the camera"
                else:
                    continue
                out.append(f"At {tc(f['start_s'])}, {msg}.")
                self.used.add(f['fact_id'])
        return out

    def shot(self, s):
        sid = s['shot_id']
        # The first sampled frame may be AFTER the declared cut (24 fps quantization).
        at = min(f['start_s'] for f in self.rows(sid, 'camera', 'camera_relation'))
        head = f"[Shot {s['index']+1}] "
        if s['index']:
            head += f"At {tc(s['start_s'])}, the camera cuts to a new view. "
        out = [head + self.camera(sid, at), 'Initial composition:']
        states = {i: self.state(sid, i, at) for i in self.entities}
        vis = [i for i in self.entities if states[i] in ('VISIBLE','APPROX')]
        def sortkey(i):
            b = self.one(sid, i, 'screen_bounds', at=at)
            return (0 if i in self.characters else 1, b['x_min'] if b else 2, i)
        for i in sorted(vis, key=sortkey):
            out.append(self.visible_entity(sid, i, at, states[i]))
        # No exact cast count when an unknown/near-clipped character exists. Never invent visible body parts.
        for i in self.characters:
            state = states[i]
            if state == 'OUTSIDE': out.append(f"{self.label(i)} is outside the frame in its initial composition.")
            if state == 'BEHIND': out.append(f"{self.label(i)} is behind the camera in its initial composition.")
            if state == 'OCCLUDED': out.append(f"{self.label(i)} is hidden from view in its initial composition.")
        # Existing opening resolver must supply these links, not a second geometry engine.
        for opening, targets in self.opening_links.get(sid, []):
            targets = [i for i in targets if states.get(i) == 'VISIBLE']
            if targets:
                out.append(f"Through {self.ref(opening)}, {', '.join(self.ref(i) for i in targets)} {'is' if len(targets)==1 else 'are'} visible.")
        for i in vis:
            a = self.one(sid, i, 'screen_axis', at=at)
            if a and not a.get('entirely_off_frame'):
                p = f"The projected top axis of {self.label(i)} is {a['orientation']}"
                if a.get('screen_direction') and a['orientation'] != 'vertical':
                    p += f" toward {a['screen_direction'].replace('_','-')}"
                elif a['orientation'] == 'vertical' and a.get('near_y') is not None and a.get('far_y') is not None:
                    if a['far_y'] < a['near_y']:
                        p += ', extending upward in screen projection'
                    elif a['far_y'] > a['near_y']:
                        p += ', extending downward in screen projection'
                if a.get('depth_direction') == 'recedes':
                    p += ', receding from the camera'
                elif a.get('depth_direction') == 'level':
                    p += ', at approximately constant depth'
                out.append(p + '.')
        out.extend(self.events(sid))
        for track in self.r.get('object_tracks', ()):
            identity = track.get('char_id')
            if identity not in self.entities or self.entities[identity]['kind'] != 'object':
                continue
            for key in track.get('keyframes', ()):
                time = key.get('time_s')
                centre = key.get('center_m') or ()
                if time is None or not s['start_s'] <= time <= s['end_s'] or len(centre) != 3:
                    continue
                out.append(f"At {tc(time)}, {self.label(identity)} has centre "
                           f"X {num(centre[0])}, Y {num(centre[1])}, Z {num(centre[2])} m; "
                           f"yaw {num(key['yaw_deg'])}°, pitch {num(key['pitch_deg'])}°, "
                           f"roll {num(key['roll_deg'])}°.")
        return '\n'.join(out)

    def speech(self):
        if not self.r.get('speech_complete', False):
            raise ValueError('Incomplete speech contract')
        result = []
        speakers = {}
        for e in sorted(self.r['speech'], key=lambda x: x['start_s']):
            actor = e['actor_id']
            speakers.setdefault(actor, len(speakers)+1)
            result.append({'actor_id': actor, 'start_s': e['start_s'], 'end_s': e['end_s'],
                'text': f"At {tc(e['start_s'])}, {self.ref(actor)} (S{speakers[actor]}) speaks in {e['language']} until {tc(e['end_s'])}: <d>[{e['language']}] {e['text']}</d>"})
        return result

    def compile(self):
        """Returns blocks, NOT final H3 prompt. Existing six-section assembly owns final output."""
        cuts = [tc(s['start_s']) for s in self.shots[1:]]
        summary = f"[reference generation] A {num(self.r['duration_s'])}-second, {len(self.shots)}-shot take."
        if cuts:
            summary += ' Hard cuts at ' + ', '.join(cuts) + '.'
        return {'summary': summary, 'world': self.world(),
                'shots': {s['shot_id']: self.shot(s) for s in self.shots},
                'speech': self.speech(), 'diagnostics': self.diagnostics.copy()}


def compile_direct_geometry(payload, *, names=None, opening_links=None, subject_ids=None):
    return DirectTemplate(payload, names, opening_links, subject_ids).compile()
