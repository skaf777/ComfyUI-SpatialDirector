"""Fact-first cinematic cards for SpatialDirector, revision 1.0c.

Reads the existing semantic_facts/2 registry. No geometry engine, LLM or old
spatial prose is used. A shot is rendered once from stable IDs and typed facts.
The original Render continues to own projection, rasterization, author actions,
speech and per-frame change detection. This module has no external dependencies.
"""
from dataclasses import dataclass
from collections import defaultdict
from itertools import combinations
import math
import re

OPPOSITE = {'north':'south','south':'north','east':'west','west':'east'}


def clean(text):
    return re.sub(r'\s+', ' ', str(text)).strip().rstrip('.')


def join(items):
    items = list(items)
    return ', '.join(items[:-1]) + ' and ' + items[-1] if len(items)>1 else (items[0] if items else '')


def num(x, n=2):
    return f'{float(x):.{n}f}'.rstrip('0').rstrip('.')


def percent(x):
    v = float(x)*100
    return f'{v:.1f}'.rstrip('0').rstrip('.') if 0 < v < 1 or 99 < v < 100 else str(round(v))


def span(b, axis='x'):
    lo, hi = float(b[axis+"_min"]), float(b[axis+"_max"])
    a, z = percent(lo), percent(hi)
    if lo < hi and a == z:
        for precision in (1, 2, 3, 4):
            a = f'{100*lo:.{precision}f}'.rstrip('0').rstrip('.')
            z = f'{100*hi:.{precision}f}'.rstrip('0').rstrip('.')
            if a != z:break
    return f'{a}–{z}%'


def bounds_ok(b):
    try:
        return all(0 <= float(b[a+'_min']) < float(b[a+'_max']) <= 1 for a in ('x','y'))
    except (KeyError, TypeError, ValueError):
        return False


def overlap(a,b,axis):
    return max(0., min(float(a[axis+'_max']),float(b[axis+'_max']))-max(float(a[axis+'_min']),float(b[axis+'_min'])))


def region(b):
    x=(float(b['x_min'])+float(b['x_max']))/2
    return 'extreme left' if x<.10 else 'left' if x<.34 else 'centre-left' if x<.46 else 'centre' if x<=.54 else 'centre-right' if x<=.66 else 'right' if x<=.90 else 'extreme right'


def cardinal(x,z):
    return ('east' if x>=0 else 'west') if abs(x)>=abs(z) else ('south' if z>=0 else 'north')


def aligned_cardinal(x,z):
    return cardinal(x,z) if math.hypot(x,z)>0 and max(abs(x),abs(z))/math.hypot(x,z)>=.92 else None


@dataclass(frozen=True)
class Claim:
    text: str
    facts: tuple
    kind: str


class FactIndex:
    def __init__(self,registry):
        self.r=registry
        self.entities={e['source_id']:e for e in registry['entities']}
        if len(self.entities)!=len(registry['entities']):
            raise ValueError('duplicate entity IDs')
        self.facts=defaultdict(list)
        self.by_id={}
        for f in registry['facts']:
            if f['fact_id'] in self.by_id:
                raise ValueError('duplicate fact IDs')
            self.by_id[f['fact_id']]=f
            self.facts[(f.get('shot_id'),f['subject_id'],f['predicate'])].append(f)
        self.shots={s['shot_id']:s for s in registry['shots']}
        self.characters=sorted((e for e in self.entities.values() if e['kind']=='character' and e.get('present',True)),key=lambda e:(e.get('picture') is None,e.get('picture') or 0,e['source_id']))
        self.numbers={e['source_id']:i+1 for i,e in enumerate(self.characters)}
        self.moving={f['subject_id'] for f in registry['facts'] if f['predicate']=='character_move'}
        self.supports=defaultdict(list)
        self.contained=defaultdict(list)
        for f in registry['facts']:
            if f.get('shot_id') is not None: continue
            v=f['value']
            if f['predicate']=='support' and v.get('relation')=='supported_on_top':self.supports[v['parent_id']].append(f)
            if f['predicate']=='containment':self.contained[v['parent_id']].append(f)
        self.station={}
        for e in self.characters:
            hits=[f for f in self.get(None,e['source_id'],'relative_position') if f['value'].get('relation')=='station']
            if len(hits)==1:self.station[e['source_id']]=hits[0]

    def get(self,s,e,p): return self.facts.get((s,e,p),())
    def one(self,s,e,p):
        hits=self.get(s,e,p)
        if not hits:return None
        if len(hits)>1 and any(h['value']!=hits[0]['value'] for h in hits[1:]):
            raise ValueError(f'conflicting {p} facts for {e} in {s}')
        return hits[0]
    def value(self,s,e,p):
        f=self.one(s,e,p)
        return f['value'] if f else {}
    def ids(self,*facts):
        return tuple(dict.fromkeys(f['fact_id'] for f in facts if f))
    def station_at(self,s,e):
        scoped=[f for f in self.get(s,e,'relative_position') if f['value'].get('relation')=='station']
        if len(scoped)==1:return scoped[0]
        if e not in self.moving or self.shots[s]['index']==0:return self.station.get(e)
        return None
    def support_id(self):
        votes=defaultdict(int)
        for f in self.station.values():votes[f['value']['parent_id']]+=1
        return max(votes,key=lambda k:(votes[k],k)) if votes else None


def local_footprint(entity,point):
    """Only classify a point relative to an existing oriented footprint.
    No inference of depth, visibility or occlusion from this classification.
    """
    try:
        a=math.radians(float(entity['yaw_deg'] or 0)); w=float(entity['width_m']); d=float(entity['depth_m'])
        x=float(point[0])-float(entity['x_m']); z=float(point[2])-float(entity['z_m'])
    except (KeyError,TypeError,ValueError):return None
    if min(w,d)<=0:return None
    u=(math.cos(a),-math.sin(a)); v=(math.sin(a),math.cos(a))
    if d>w:u,v=v,u;w,d=d,w
    along=x*u[0]+z*u[1]; lateral=x*v[0]+z*v[1]
    lx=aligned_cardinal(*u); ly=aligned_cardinal(*v)
    end=(lx if along>=0 else OPPOSITE[lx]) if lx else None
    side=(ly if lateral>=0 else OPPOSITE[ly]) if ly else None
    outside_u=abs(along)>w/2+1e-8;outside_v=abs(lateral)>d/2+1e-8
    sector='corner' if outside_u and outside_v else 'end' if outside_u else 'side' if outside_v else 'inside'
    return {'sector':sector,'end':end,'side':side,'along':along,'lateral':lateral,'half_length':w/2,'half_width':d/2,
            'gap':math.hypot(max(0,abs(along)-w/2),max(0,abs(lateral)-d/2))}


def camera_station_relation(station,sector):
    """A footprint side is a topological relation, not a camera-line claim."""
    if not station or not sector:return ''
    end,side=station.get('end'),station.get('side_world')
    if sector['sector']=='side' and sector['side'] and side:
        if side==sector['side']:return 'on the same long-edge side as the camera' if sector['sector']=='side' else 'on the camera-facing long-edge half-plane'
        if side==OPPOSITE[sector['side']]:return 'across the long sides from the camera' if sector['sector']=='side' else 'on the opposite long-edge half-plane from the camera'
    if sector['sector']=='end' and sector['end'] and end:
        if end==sector['end']:return 'at the camera-facing end'
        if end==OPPOSITE[sector['end']]:return 'at the opposite end from the camera'
    if sector['sector']=='corner':
        # Both signed components lie outside the footprint: preserve both physical relations.
        # They do not determine ray occlusion or centre-depth order.
        parts=[]
        if sector['side'] and side==sector['side']:parts.append(f'on the camera-facing {side} long-edge side')
        elif sector['side'] and side==OPPOSITE[sector['side']]:parts.append(f'on the opposite {side} long-edge side')
        if sector['end'] and end==sector['end']:parts.append(f'at the camera-facing {end} end')
        elif sector['end'] and end==OPPOSITE[sector['end']]:parts.append(f'at the opposite {end} end')
        return ', '.join(parts)
    # Inside footprint: do not infer a side from the sign of a local coordinate.
    return ''


class Projection:
    def __init__(self,registry,labels=None,numbers=None,wall_names=None,anchor_poses=None):
        self.i=FactIndex(registry)
        self.labels=dict(labels or {})
        self.numbers=numbers or self.i.numbers
        self.wall_names=dict(wall_names or {})
        self.anchor_poses=anchor_poses or {}
        self._qualify_walls()
        self._qualify_objects()
        self.diagnostics=[]
    def name(self,key):
        if key in self.wall_names:return clean(self.wall_names[key])
        return clean(self.labels.get(key,self.i.entities.get(key,{}).get('label',key)))
    def wall(self,key):return self.name(key)
    def _qualify_walls(self):
        # Distinguish separate wall surfaces; only assert the far side of a
        # named opening if the entire wall lies beyond its footprint plane.
        entities=self.i.entities;anchor=entities.get(self.i.support_id())
        portals=[e for e in entities.values() if e.get('kind') in ('opening','placeholder') and re.search(r'\b(?:passage|opening|portal|doorway)\b',(e.get('label') or '')+' '+(e.get('description') or ''),re.I)]
        def located(e):
            try:return all(math.isfinite(float(e[k])) for k in ('x_m','z_m','width_m','depth_m'))
            except (TypeError,ValueError,KeyError):return False
        portal=portals[0] if anchor and located(anchor) and len(portals)==1 and located(portals[0]) else None
        def centre(e):return float(e['x_m']),float(e['z_m'])
        def axes(e):
            a=math.radians(float(e.get('yaw_deg') or 0));return (math.cos(a),-math.sin(a)),(math.sin(a),math.cos(a))
        def dot(a,b):return a[0]*b[0]+a[1]*b[1]
        if portal:
            u,normal=axes(portal); px,pz=centre(portal);ax,az=centre(anchor)
            if dot((ax-px,az-pz),normal)>0:normal=(-normal[0],-normal[1])
            if abs(dot((ax-px,az-pz),normal))<=float(portal['depth_m'])/2:portal=None
        groups=defaultdict(list)
        for k,e in entities.items():
            if e['kind']!='wall':continue
            original=clean(self.wall_names.get(k,self.labels.get(k,e['label'])))
            label=original
            if portal and located(e) and e.get('picture') is None:
                x,z=centre(e);delta=(x-px,z-pz);along=dot(delta,normal);wu,wv=axes(e)
                radius=abs(dot(wu,normal))*float(e['width_m'])/2+abs(dot(wv,normal))*float(e['depth_m'])/2
                half=float(portal['depth_m'])/2
                if along-radius>=half-.05:
                    label+=f' beyond {clean(portal["label"])}'
                elif abs(along)<=radius+half+.05 and 'internal' in original.lower():
                    side=aligned_cardinal(*(dot(delta,u)*v for v in u))
                    if side:label+=f' on the {side} side of {clean(portal["label"])}'
            groups[label].append(k)
        for label,keys in groups.items():
            for index,k in enumerate(sorted(keys,key=lambda k:(entities[k]['z_m'] or 0,entities[k]['x_m'] or 0,k)),1):
                self.wall_names[k]=label+(f' (segment {index})' if len(keys)>1 else '')
    def _qualify_objects(self):
        # Distinguish near-identical names at different proven wall stations.
        # Keep the same name in initial composition and later events.
        groups=defaultdict(list);wall={}
        for f in self.i.by_id.values():
            v=f['value'];k=v.get('parent_id')
            if f.get('shot_id') is None and f['predicate']=='relative_position' and v.get('relation')=='near_wall' and k in self.wall_names:
                wall[f['subject_id']]=k
        for k in wall:
            if k not in self.i.entities:continue
            words=re.findall(r'\w+',self.name(k).casefold())
            sig=tuple(w[:-1] if len(w)>3 and w.endswith('s') else w for w in words if w not in ('a','an','the'))
            groups[sig].append(k)
        for keys in groups.values():
            if len(keys)<2 or len({wall[k] for k in keys})!=len(keys):continue
            for k in keys:self.labels[k]=f'{self.name(k)} (along {self.wall(wall[k])})'
    def entity(self,key):return self.i.entities[key]
    def station_text(self,f):
        if not f:return ''
        v=f['value'];parent=self.name(v['parent_id']);side=v.get('side_world');end=v.get('end')
        if side and end:return f'at the {end} end of the {side} side of {parent}'
        if side:return f'on the {side} side of {parent}'
        if v.get('local_side'):return f'at the stated {v["local_side"]} station of {parent}'
        return f'at the resolved station of {parent}'
    def reference_colour(self,e):
        return self.i.value(None,e,'reference_binding').get('proxy_color')
    def visible(self,s,e):
        v=self.i.value(s,e,'visibility'); b=self.i.value(s,e,'screen_bounds')
        if v.get('category')!='V':return False
        if not bounds_ok(b):
            if self.entity(e)['kind']=='character':raise ValueError(f'visible character {e} lacks valid frame bounds in {s}')
            self.diagnostics.append(f'{s}: visible object {e} lacks valid frame bounds')
            return False
        return True
    def depth(self,s,e):return self.i.value(s,e,'depth').get('centre_m')
    def opening_camera(self,s,anchor):
        c=self.i.one(s,'camera','camera_relation'); sh=self.i.shots[s];v=c['value'] if c else {}
        if not v:
            v={'x_m':sh.get('camera_x_m'),'y_m':sh.get('camera_y_m'),'z_m':sh.get('camera_z_m'),'target_x_m':sh.get('target_x_m'),'target_y_m':sh.get('target_y_m'),'target_z_m':sh.get('target_z_m'),'fov_y_deg':sh.get('fov_y_deg')}
        if any(v.get(k) is None for k in ('x_m','y_m','z_m')):return Claim('Opening camera position not established.',self.i.ids(c),'camera'),None
        pos=(v['x_m'],v['y_m'],v['z_m']); sector=local_footprint(self.anchor_poses.get((s,anchor),self.entity(anchor)),pos) if anchor in self.i.entities else None
        text=f'Opening camera at {num(v["y_m"])} m above floor'
        facts=[c]
        if sector:
            n=self.name(anchor);end,side=sector['end'],sector['side'];q=sector['sector']
            if q=='end':where=f'off the {end or "resolved"} short end'
            elif q=='side':where=f'on the {side or "resolved"} long side'+(f' near its {end} end' if end and abs(sector['along'])>=sector['half_length']*.5 else '')
            elif q=='corner':where=f'in the {side+"-"+end if side and end else "resolved"} corner sector'
            else:where='over the footprint'+(f' near its {end} end' if end and abs(sector['along'])>=sector['half_length']*.5 else '')
            text+=f', {where} of {n} ({num(sector["gap"])} m footprint gap)'
            facts.append(self.i.one(None,anchor,'physical_position'))
        elif v.get('anchor_id') in self.i.entities and v.get('anchor_side'):
            text+=f', {v["anchor_side"]} of {self.name(v["anchor_id"])}'
        direction=v.get('direction_world')
        if direction:text+=f', looking {direction}'
        if all(v.get(k) is not None for k in ('target_x_m','target_y_m','target_z_m')):
            delta=[float(v['target_'+a+'_m'])-float(v[a+'_m']) for a in 'xyz']; horiz=math.hypot(delta[0],delta[2])
            if horiz or delta[1]:
                angle=math.degrees(math.atan2(delta[1],horiz))
                if abs(angle)>.5:text+=f' and {num(abs(angle),1)}° {"upward" if angle>0 else "downward"}'
        if v.get('fov_y_deg') is not None:text+=f', vertical FOV {num(v["fov_y_deg"],1)}°'
        text+='.'
        if v.get('subject_id') in self.i.entities and v.get('eye_distance_m') is not None:
            text+=f' Camera-to-eye distance for {self.name(v["subject_id"])} is {num(v["eye_distance_m"])} m.'
        # The screen-axis relation is taken from the projected axis, not the viewing angle.
        axis=self.i.one(s,anchor,'screen_axis') if anchor else None
        if axis:
            a=axis['value'];orient=a.get('orientation');d=a.get('screen_direction');depth=a.get('depth_direction')
            if orient and not a.get('entirely_off_frame'):
                text+=f' The {self.name(anchor)} long axis projects { {"horizontal":"nearly horizontally","vertical":"vertically","diagonal":"diagonally"}.get(orient,orient)}'
                if depth=='recedes':
                    # Describe explicit near-to-far endpoint direction, including vertical component.
                    if d in ('screen_left','screen_right'):
                        vertical=''
                        if orient=='diagonal' and a.get('far_y') is not None and a.get('near_y') is not None and abs(a['far_y']-a['near_y'])>.01:
                            vertical='upper ' if a['far_y']<a['near_y'] else 'lower '
                        text+=f', receding toward {vertical}{d.replace("_","-")}'
                    elif a.get('far_y') is not None and a.get('near_y') is not None and abs(a['far_y']-a['near_y'])>.01:text+=f', receding toward the {"upper" if a["far_y"]<a["near_y"] else "lower"} frame'
                    else:text+=', receding into depth'
                text+='.';facts.append(axis)
        return Claim(text,self.i.ids(*facts),'camera'),sector
    def cast_claim(self,s,e,sector,anchor):
        i=self.i;b=i.value(s,e,'screen_bounds');d=i.value(s,e,'depth');v=i.value(s,e,'camera_view');sta=i.station_at(s,e);occ=i.value(s,e,'occlusion');crop=i.value(s,e,'crop')
        en=self.entity(e);pic=en.get('picture');subject=self.numbers[e];name=self.name(e)
        t=f'{name} | <Subject {subject}> | '+(f'Picture {pic}' if pic is not None else 'Picture unassigned')+' | '
        t+=f'screen-{region(b).replace(chr(32),chr(45))}, width {span(b)}, height {percent(b["y_max"]-b["y_min"])}%'
        if d.get('centre_m') is not None:t+=f', centre depth {num(d["centre_m"])} m'
        t+=f', vertical extent {span(b,"y")} from the top.'
        if sta:
            text=self.station_text(sta)
            if text:t+=' '+text[0].upper()+text[1:]
            local=camera_station_relation(sta['value'],sector) if sta['value'].get('parent_id')==anchor else ''
            if local:t+=f', {local}'
            if text:t+='.'
        if v.get('view_type'):
            view=v['view_type'];side=v.get('camera_side')
            t+=f' {view.capitalize()} view'+(f' from {side}' if side and side not in ('front','behind','rear') else '')+'.'
        if v.get('body_world_direction'):t+=f' Torso faces {v["body_world_direction"]}'
        if v.get('body_screen_direction'):t+=f', projects {v["body_screen_direction"]}' if v.get('body_world_direction') else f' Torso projects {v["body_screen_direction"]}'
        if v.get('body_world_direction') or v.get('body_screen_direction'):t+='.'
        if crop.get('edges'):t+=f' Cropped at {join(crop["edges"])} frame edge'+('s' if len(crop['edges'])>1 else '')+'.'
        if occ.get('relation')=='partly_occluded' and occ.get('occluder_ids'):
            t+=f' Partly hidden by {join(self.name(k) for k in occ["occluder_ids"] if k in i.entities)}.' if any(k in i.entities for k in occ['occluder_ids']) else ' Partly occluded; occluder unresolved.'
        if occ.get('relation')=='partly_occluded' and occ.get('visible_fraction_pct') is not None:
            t+=f' About {num(occ["visible_fraction_pct"],1)}% of its in-frame projection remains visible.'
        fs=[i.one(s,e,p) for p in ('visibility','screen_bounds','depth','camera_view','crop','occlusion')]+[sta,i.one(None,e,'identity'),i.one(None,e,'reference_binding')]
        return Claim(t,i.ids(*fs),'cast')
    def depth_relationship(self,s,visible):
        i=self.i;items=sorted(((float(self.depth(s,e)),e) for e in visible if self.depth(s,e) is not None))
        if len(items)<2:return None
        clusters=[]
        for depth,e in items:
            # "similar centre depth" is an explicit approximate grouping, not a volume or occlusion claim.
            if clusters and depth-clusters[-1][0][0]<=max(.10,.05*clusters[-1][0][0]):clusters[-1].append((depth,e))
            else:clusters.append([(depth,e)])
        if len(clusters)==1:return None
        chunks=[]
        for cluster in clusters:
            names=join(self.name(e) for _,e in sorted(cluster,key=lambda pair:i.value(s,pair[1],'screen_bounds')['x_min']))
            depths=[x for x,_ in cluster]
            chunks.append(f'{names} ({num(min(depths))}{"–"+num(max(depths)) if max(depths)-min(depths)>.009 else ""} m)')
        return Claim('Character centres from nearer to farther: '+ '; then '.join(chunks)+'.',i.ids(*(i.one(s,e,'depth') for _,e in items)),'centre_depth_order')
    def overlap_claims(self,s,visible):
        i=self.i;out=[]
        for a,b in combinations(visible,2):
            x=i.value(s,a,'screen_bounds');y=i.value(s,b,'screen_bounds');ox=overlap(x,y,'x');oy=overlap(x,y,'y')
            if ox<=0:continue
            da,db=self.depth(s,a),self.depth(s,b)
            if da is not None and db is not None and da>db:a,b=b,a;da,db=db,da;x,y=y,x
            t=f'{self.name(a)} and {self.name(b)} share a horizontal screen region'
            if ox>0 and oy>0:t+=f' and their visible rectangles overlap (vertical ranges {span(x,"y")} and {span(y,"y")})'
            elif oy<=0:t+=f', at different vertical levels ({span(x,"y")} and {span(y,"y")}), without rectangle overlap'
            if da is not None and db is not None and abs(float(db)-float(da))>.10:t+=f'; {self.name(b)} has a farther centre depth by {num(float(db)-float(da))} m'
            t+='.'
            out.append(Claim(t,i.ids(*(i.one(s,e,p) for e in (a,b) for p in ('screen_bounds','depth'))),'projection_relation'))
        return out
    def object_clause(self,s,e,compact=False):
        i=self.i;b=i.value(s,e,'screen_bounds');d=i.value(s,e,'depth');v=i.value(s,e,'visibility');crop=i.value(s,e,'crop');occ=i.value(s,e,'occlusion');name=self.name(e)
        if self.entity(e)['kind']=='wall':name=self.wall(e)
        # The metric describes the region of the proxy, not the exact shape of the reference object.
        proxy=str(b.get('bounds_type','')).startswith('approximate') or 'proxy' in str(v.get('basis',''))
        t=f'{name} ({region(b)}, x {span(b)}'
        t+=f', y {span(b,"y")}'
        if d.get('centre_m') is not None:t+=f', centre depth {num(d["centre_m"])} m'
        if proxy:t+=', proxy region'
        t+=')'
        if crop.get('edges'):t+=' cropped '+join(crop['edges'])
        if occ.get('relation')=='partly_occluded' and occ.get('occluder_ids'):
            labels=[self.name(k) for k in occ['occluder_ids'] if k in i.entities]
            if labels:t+=' partly hidden by '+join(labels)
        return Claim(t,i.ids(*(i.one(s,e,p) for p in ('visibility','screen_bounds','depth','crop','occlusion'))),'object')
    def composition(self,s,visible,anchor,opening_links=()):
        i=self.i;claims=[];seen=set();objects=[k for k,e in i.entities.items() if e['kind'] not in ('character','wall','opening','placeholder') and self.visible(s,k)]
        # Traverse real support/containment, not a guessed object hierarchy or screen ordering.
        def key(e):
            b=i.value(s,e,'screen_bounds');return (b.get('x_min',0),e)
        def emit_tree(parent):
            if parent in seen:return
            if parent in objects:
                c=self.object_clause(s,parent);claims.append(Claim(c.text+'.',c.facts,'anchor'));seen.add(parent)
            children=[f for f in i.supports.get(parent,()) if f['subject_id'] in objects and f['subject_id'] not in seen]
            parts=[];facts=[]
            for f in sorted(children,key=lambda f:key(f['subject_id'])):
                ch=f['subject_id'];c=self.object_clause(s,ch,True);t=c.text
                facts+=list(c.facts)+[f['fact_id']];seen.add(ch)
                contained=[g for g in i.contained.get(ch,()) if g['subject_id'] in objects and g['subject_id'] not in seen]
                for g in sorted(contained,key=lambda f:key(f['subject_id'])):
                    k=g['subject_id'];c2=self.object_clause(s,k,True);t+=f', containing {c2.text}';facts+=list(c2.facts)+[g['fact_id']];seen.add(k)
                parts.append(t)
            if parts:
                label=self.name(parent)+( '' if parent in objects else ' (support not confirmed visible at opening)')
                claims.append(Claim(f'On {label}: '+ '; '.join(parts)+'.',tuple(dict.fromkeys(facts)),'support'))
        if anchor:emit_tree(anchor)
        for parent in sorted(i.supports):
            if parent!=anchor and (parent in objects or any(f['subject_id'] in objects for f in i.supports[parent])):emit_tree(parent)
        # Link approximate transparent regions to a farther character only as a projection association.
        # The old exporter incorrectly promoted this to a verified ray intersection.
        for obj in objects:
            if not re.search(r'\b(?:transparent|clear glass)\b',self.name(obj),re.I):continue
            a=i.value(s,obj,'screen_bounds');od=self.depth(s,obj)
            if od is None:continue
            for e in visible:
                b=i.value(s,e,'screen_bounds');cd=self.depth(s,e)
                if cd is not None and cd>od and overlap(a,b,'x')>0 and overlap(a,b,'y')>0:
                    claims.append(Claim(f'{self.name(e)} has a farther centre depth than {self.name(obj)}, and their projected regions overlap. Preserve the transparent appearance; the proxy does not establish exact glass coverage.',i.ids(*(i.one(s,k,p) for k in (obj,e) for p in ('screen_bounds','depth'))),'transparent_projection'))
        # Opening links are existing geometry-derived relations, not reconstructed from prose.
        for opening,targets,evidence in opening_links:
            if opening not in i.entities:continue
            selected=[k for k in targets if k not in seen and k in i.entities and (k in objects or self.entity(k)['kind']=='wall' and self.visible(s,k))]
            if not selected:continue
            clauses=[self.object_clause(s,k,True) for k in sorted(selected,key=key)];seen.update(selected)
            claims.append(Claim(f'Beyond {self.name(opening)} in its projected view: '+ '; '.join(c.text for c in clauses)+'.',tuple(dict.fromkeys([*evidence,*(f for c in clauses for f in c.facts)])),'opening'))
        # Remaining objects are grouped by their depth relative to the visible cast, not by room side.
        # Uncertain depth is not a reason to lose an object.
        char_depths=[float(self.depth(s,e)) for e in visible if self.depth(s,e) is not None]
        bands=defaultdict(list)
        for e in objects:
            if e in seen:continue
            d=self.depth(s,e);band='Other visible equipment'
            if char_depths and d is not None:
                band='Nearer than the character centres' if d<min(char_depths) else 'Beyond the character centres' if d>max(char_depths) else 'At intermediate centre depths'
            bands[band].append(e)
        for band in ('Nearer than the character centres','At intermediate centre depths','Beyond the character centres','Other visible equipment'):
            if not bands[band]:continue
            clauses=[self.object_clause(s,e,True) for e in sorted(bands[band],key=key)]
            claims.append(Claim(band+': '+'; '.join(c.text for c in clauses)+'.',tuple(f for c in clauses for f in c.facts),'environment'))
        walls=[e for e in i.entities if self.entity(e)['kind']=='wall' and e not in seen and self.visible(s,e)]
        if walls:
            parts=[];fs=[]
            for e in sorted(walls,key=key):
                b=i.value(s,e,'screen_bounds');d=i.value(s,e,'depth')
                t=f'{self.wall(e)} at x {span(b)}, y {span(b,"y")}'
                if d.get('near_m') is not None and d.get('far_m') is not None:
                    t+=f', visible surface depths {num(d["near_m"])}–{num(d["far_m"])} m'
                parts.append(t);fs.extend(i.one(s,e,p) for p in ('screen_bounds','visibility','depth'))
            claims.append(Claim('Visible background wall regions: '+'; '.join(parts)+'.',i.ids(*fs),'walls'))
        return claims
    def shot(self,s,anchor=None,opening_links=()):
        i=self.i;anchor=anchor if anchor in i.entities else i.support_id();camera,sector=self.opening_camera(s,anchor)
        visible=[e['source_id'] for e in i.characters if self.visible(s,e['source_id'])]
        visible.sort(key=lambda e:(i.value(s,e,'screen_bounds')['x_min'],e))
        claims=[self.cast_claim(s,e,sector,anchor) for e in visible]
        absent=[]
        for ent in i.characters:
            e=ent['source_id']
            if e in visible:continue
            v=i.value(s,e,'visibility');basis=v.get('projection_status')
            state={'outside':'outside the frame','behind':'behind the camera','fully_occluded':'fully occluded','near_clip':'near-plane visibility unresolved'}.get(basis,'not confirmed visible')
            absent.append(Claim(f'{self.name(e)} | <Subject {self.numbers[e]}> | {state} at opening.',i.ids(i.one(s,e,'visibility'),i.one(None,e,'identity')),'absence'))
        comp=[];depth=self.depth_relationship(s,visible)
        if depth:comp.append(depth)
        comp+=self.overlap_claims(s,visible)
        comp+=self.composition(s,visible,anchor,opening_links)
        # Every output claim has exact source IDs (except explicitly unavailable camera).
        for claim in [camera,*claims,*absent,*comp]:
            if any(k not in i.by_id for k in claim.facts):raise ValueError('unknown evidence ID in emitted claim')
        raster_count=sum(i.value(s,e,'visibility').get('basis')=='raster_visible' for e in visible)
        quality='confirmed visible' if raster_count==len(visible) else 'visible or approximately visible'
        cast_title=f'CAST (at opening; {len(visible)} {quality} '+('character' if len(visible)==1 else 'characters')+'):'
        lines=['CAMERA: '+camera.text,cast_title,*[c.text for c in claims],*[c.text for c in absent], 'COMPOSITION: '+(' '.join(c.text for c in comp) if comp else 'No additional composition established.')]
        return lines,[camera,*claims,*absent,*comp],visible

    def support_relations(self):
        i=self.i;claims=[]
        for parent,facts in i.supports.items():
            if parent not in i.entities:continue
            a=i.entities[parent]
            children=[(f,i.entities[f['subject_id']]) for f in facts if f['subject_id'] in i.entities]
            for (fa,x),(fb,y) in combinations(children,2):
                lx=local_footprint(a,(x.get('x_m'),x.get('y_m'),x.get('z_m')));ly=local_footprint(a,(y.get('x_m'),y.get('y_m'),y.get('z_m')))
                if not lx or not ly:continue
                da=abs(lx['along']-ly['along']);dl=abs(lx['lateral']-ly['lateral'])
                if da>.25*2*lx['half_length'] or dl<max(.05,.1*2*lx['half_width']):continue
                dx=float(x['x_m'])-float(y['x_m']);dz=float(x['z_m'])-float(y['z_m'])
                side=aligned_cardinal(dx,dz)
                if not side:continue
                distance=abs(dx if side in ('east','west') else dz)
                claims.append(Claim(f'On {self.name(parent)}, {self.name(x["source_id"])} is about {num(distance)} m {side} of {self.name(y["source_id"])} (centre offset).',i.ids(fa,fb,i.one(None,x['source_id'],'physical_position'),i.one(None,y['source_id'],'physical_position')),'support_offset'))
        return claims
    def wall_equipment(self):
        i=self.i;groups=defaultdict(list);claims=[]
        for f in i.by_id.values():
            if f.get('shot_id') is not None or f['predicate']!='relative_position' or f['value'].get('relation')!='near_wall':continue
            k=f['value'].get('parent_id')
            if k in i.entities and i.entities[k]['kind']=='wall' and f['subject_id'] in i.entities:groups[k].append(f)
        for k,fs in groups.items():
            w=i.entities[k];a=math.radians(float(w.get('yaw_deg') or 0));ux,uz=math.cos(a),-math.sin(a)
            axis=aligned_cardinal(ux,uz)
            if axis in ('west','north'):ux,uz=-ux,-uz;axis=OPPOSITE[axis]
            have_positions=all(i.entities[f['subject_id']].get('x_m') is not None and i.entities[f['subject_id']].get('z_m') is not None for f in fs)
            ordered=sorted(fs,key=lambda f:float(i.entities[f['subject_id']]['x_m'])*ux+float(i.entities[f['subject_id']]['z_m'])*uz) if have_positions else fs
            if not have_positions:axis=None
            names=[self.name(f['subject_id']) for f in ordered]
            direction=' from west to east' if axis=='east' else ' from north to south' if axis=='south' else ''
            t=f'Along {self.wall(k)}{direction}: '+', '.join(names)+'.'
            claims.append(Claim(t,i.ids(*ordered,i.one(None,k,'physical_position'),*(i.one(None,f['subject_id'],'physical_position') for f in ordered)),'wall_equipment_order'))
        return claims
    def temporal_supplement(self,s):
        # Existing raster changes remain authoritative; preserve the missing
        # optics and camera-relative projection evidence, not invented exits.
        i=self.i;claims=[]
        def time(x):return f'{float(x):.3f} s'
        for f in i.by_id.values():
            if f.get('shot_id')!=s:continue
            v=f['value'];p=f['predicate']
            if p=='camera_move':
                m=re.search(r'\bFOV\s+([\d.]+)\s+to\s+([\d.]+)\s+degrees',str(v.get('detail') or ''),re.I)
                if m and v.get('at_s') is not None and v.get('end_s') is not None:
                    start=max(float(v['at_s']),i.shots[s]['frame_indices'][0]/float(i.r['fps'])) if i.r.get('fps') and i.shots[s].get('frame_indices') else float(v['at_s'])
                    a,b=map(float,m.groups());end=v['end_s'];t=f'From {time(start)} to {time(end)}, the vertical field of view '+('narrows' if b<a else 'widens' if b>a else 'remains fixed')+f' from {num(a,2)}° to {num(b,2)}°.'
                    claims.append(Claim(t,(f['fact_id'],),'optics_change'))
            elif p=='visibility_change' and v.get('after') in ('BEHIND','B','NEAR_CLIP') and f['subject_id'] in i.entities and i.entities[f['subject_id']]['kind']=='character':
                after=v['after'];when=v.get('at_s');before=v.get('before');name=self.name(f['subject_id']);cause=v.get('cause')
                if when is None:continue
                t=f'At {time(when)}, the projection state for {name} changes from '+{'NEAR_CLIP':'near-plane unresolved','BEHIND':'behind the camera','B':'behind the camera'}.get(before,str(before).lower())+' to '+('behind the camera' if after in ('BEHIND','B') else 'near-plane unresolved')
                t+= ' due to camera movement' if cause=='camera' else ' due to character movement' if cause=='character' else ''
                t+='. This is geometric projection evidence, not a confirmed visible entrance or exit.'
                claims.append(Claim(t,(f['fact_id'],),'projection_change'))
        return claims
    def staging(self):
        """One fixed world graph: stations, torso directions and explicit pair links.
        Wall distances are retained only for the two closest reported body walls.
        """
        i=self.i;claims=[];groups=defaultdict(list)
        for e in i.characters:
            k=e['source_id'];f=i.station.get(k);o=i.one(None,k,'body_orientation');v=o['value'] if o else {}
            st=f['value'] if f else {};name=self.name(k);text=f'{name} (<Subject {self.numbers[k]}>)'
            if f:
                text+=' is positioned '+self.station_text(f)
                gap=next((x for x in i.get(None,k,'distance') if x.get('object_id')==st.get('parent_id') and x['value'].get('measurement')=='base_point_to_footprint'),None)
                detail=[]
                if st.get('distance_to_end_m') is not None and st.get('end'):detail.append(f'{num(st["distance_to_end_m"])} m from the {st["end"]} end')
                if gap:detail.append(f'{num(gap["value"]["distance_m"])} m from the edge')
                if detail:text+=' ('+join(detail)+')'
            else:gap=None;text+=' has no named station established'; pos=i.one(None,k,'physical_position')
            text+='.';fs=[f,o,gap,i.one(None,k,'identity')]
            if not f:
                rels=[x for x in i.get(None,k,'relative_position') if x['value'].get('relation') in ('nearest_character','nearest_object') and x['value'].get('parent_id') in i.entities]
                for x in rels:
                    vv=x['value']; target=self.name(vv['parent_id']); ls=vv.get('local_side'); fw=vv.get('local_forward'); lm=vv.get('local_left_m'); fm=vv.get('local_forward_m')
                    if lm is not None and fm is not None:
                        text+=f' {target} is {num(abs(lm))} m to the anatomical {ls} and {num(abs(fm))} m {fw} of {name}.';fs.append(x)
                    elif vv.get('distance_to_end_m') is not None:
                        text+=f' Nearest named object: {target}, {num(vv["distance_to_end_m"])} m footprint gap.';fs.append(x)
                if not rels and pos and all(pos['value'].get(a+'_m') is not None for a in 'xyz'):
                    text+=' Initial world centre: '+', '.join(a+'='+num(pos['value'][a+'_m'])+' m' for a in 'xyz')+'.';fs.append(pos)
            if f:
                for x in i.get(None,k,'relative_position'):
                    vv=x['value']
                    if vv.get('relation')=='nearest_object' and vv.get('parent_id') in i.entities and vv.get('distance_to_end_m') is not None:
                        text+=f' Nearest named equipment: {self.name(vv["parent_id"])}, {num(vv["distance_to_end_m"])} m footprint gap.';fs.append(x)
            direction=v.get('body_direction')
            if direction:
                text+=f' Torso faces {direction}'
                if v.get('relation')=='along' and f:text+=' along that side'
                target=v.get('facing_id')
                if target in i.entities and v.get('relation') in ('along','worktop'):text+=f' toward {self.name(target)}'
                if f and st.get('side_world') in OPPOSITE and direction in OPPOSITE:
                    table_direction=OPPOSITE[st['side_world']]
                    anatomical_left={'north':'west','west':'south','south':'east','east':'north'}[direction]
                    rel='ahead' if table_direction==direction else 'behind' if table_direction==OPPOSITE[direction] else 'on the anatomical left' if table_direction==anatomical_left else 'on the anatomical right'
                    text+=f', with {self.name(st["parent_id"])} {rel}'
                text+='.'
            wall_facts=[x for x in i.get(None,k,'relative_position') if x['value'].get('relation')=='wall_relation' and x['value'].get('distance_to_end_m') is not None and x['value'].get('parent_id') in i.entities]
            wall_facts.sort(key=lambda x:x['value']['distance_to_end_m'])
            if wall_facts:
                w=[]
                for x in wall_facts[:2]:
                    vv=x['value'];w.append(f'{self.wall(vv["parent_id"])} {num(vv["distance_to_end_m"])} m {str(vv.get("vertical_relation") or "away").replace("_"," ")}');fs.append(x)
                text+=' Nearest reported body-wall relations: '+join(w)+'.'
            claims.append(Claim(text,i.ids(*fs),'world_station'))
            if f:groups[(st.get('parent_id'),st.get('side_world'))].append((k,f))
        for (parent,side),group in groups.items():
            if side and len(group)>1:
                names=join(self.name(k) for k,_ in group)
                t=f'{names} share the same {side} side of {self.name(parent)}'
                refs=[f for _,f in group]
                if len(group)==2 and all(i.entities[k].get(axis) is not None for k,_ in group for axis in ('x_m','z_m')):
                    a,b=(i.entities[k] for k,_ in group)
                    gap=math.hypot(float(a['x_m'])-float(b['x_m']),float(a['z_m'])-float(b['z_m']))
                    t+=f', about {num(gap)} m apart in plan'
                    refs.extend(i.one(None,e['source_id'],'physical_position') for e in (a,b))
                claims.append(Claim(t+'.',i.ids(*refs),'same_world_side'))
        for a,b in combinations(i.characters,2):
            x,y=a['source_id'],b['source_id'];fa=i.station.get(x);fb=i.station.get(y)
            if not fa or not fb:continue
            va,vb=fa['value'],fb['value'];side=va.get('side_world')
            if side not in OPPOSITE or vb.get('side_world')!=OPPOSITE[side] or va.get('parent_id')!=vb.get('parent_id') or not va.get('end') or va.get('end')!=vb.get('end'):continue
            # Only assert near-opposite alignment if the actual stations have close along-axis positions.
            # This is not a statement that both torsos face one another.
            parent=va['parent_id'];along_a,along_b=va.get('along_fraction'),vb.get('along_fraction')
            if along_a is None or along_b is None or abs(along_a-along_b)>.08:continue
            df=next((f for f in i.get(None,x,'distance') if f.get('object_id')==y and f['value'].get('measurement')=='centre_to_centre'),None)
            if df is None:df=next((f for f in i.get(None,y,'distance') if f.get('object_id')==x and f['value'].get('measurement')=='centre_to_centre'),None)
            text=f'{self.name(x)} and {self.name(y)} stand opposite one another across {self.name(parent)} at its {va["end"]} end'
            if df:text+=f' ({num(df["value"]["distance_m"])} m centre to centre)'
            claims.append(Claim(text+'.',i.ids(fa,fb,df),'opposite_world_stations'))
        return claims
