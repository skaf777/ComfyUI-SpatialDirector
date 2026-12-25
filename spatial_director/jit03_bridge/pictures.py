"""Experimental regional Picture references, adapted from the JiT 04 bridge.

Derived from TencentARC/JiT-World 5a357f2; see the bundled Apache licenses.
"""
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class Picture:
    number: int
    track: str
    z: torch.Tensor   # H3 VAE-normalized [24,h,w], one still
    kind: str = 'actor'   # actor, wall or prop

def validate(pictures):
    numbers, tracks = set(), set()
    for p in pictures:
        if type(p.number) is not int or not 1 <= p.number <= 9 or p.number in numbers:
            raise ValueError('Picture numbers must be unique 1..9')
        if not isinstance(p.track,str) or not p.track or p.track in tracks:
            raise ValueError('One explicit binding per track in this prototype')
        if p.kind not in ('actor','wall','prop'):
            raise ValueError('Bad entity type')
        z = p.z
        if (z.ndim != 3 or z.shape[0] != 24 or min(z.shape[1:]) < 2 or any(d%2 for d in z.shape[1:])
                or not z.is_floating_point() or not torch.isfinite(z).all()):
            raise ValueError('Expected finite [24,even h,even w] normalized image latent')
        numbers.add(p.number)
        tracks.add(p.track)

def attach(cs, pictures, device, patch):
    """Call after temporal validation AND align_live_tracks. Never mutate cached source."""
    active=cs[-1]
    ids=list(dict.fromkeys(t for c in cs for t in c['track_ids']))
    if any(len(set(c['track_ids']))!=len(c['track_ids']) for c in cs):
        raise ValueError('Duplicate track')
    mask=active['object_spatial_mask'].cpu().bool()
    if mask.shape != (1950,len(ids)):
        raise ValueError('Expected aligned object columns')
    by_id={p.track:p for p in pictures}
    actor_ids=set(active.get('actor_track_ids', ()))
    actors=[i for i,t in enumerate(ids) if t in actor_ids or (t in by_id and by_id[t].kind=='actor')]
    # Conservative fallback for boxes only. Prefer exact visible-ID masks.
    occ=mask[:,actors].sum(1)
    refs=list(cs[0].get('memory_references') or [])
    gates={}
    for p in sorted(pictures,key=lambda p:p.number):
        if p.track not in active['track_ids']:
            continue
        col=ids.index(p.track)
        visible=mask[:,col]
        if 'visible_by_track' in active and p.track in active['visible_by_track']:
            # Caller supplies exclusive owner after depth test and temporal aggregation.
            v=active['visible_by_track'][p.track].cpu()
            if v.dtype!=torch.bool or v.shape!=(1950,) or (v & ~visible).any():
                raise ValueError('Invalid visible gate')
            gate=v
        else:
            gate=visible & (occ == (1 if p.kind=='actor' else 0))
        if not gate.any(): continue
        b=-3-p.number   # never collides with first/scene history
        gates[b]=(col,gate)
        _,h,w=p.z.shape
        refs.append(dict(rows=patch(p.z.to(device)),latent_h=h,latent_w=w,
                         group=col,block=b,reference_kind='picture',picture_index=p.number))
    if gates:
        actor_gates=[v for g,v in gates.values() if g in actors]
        if actor_gates and (torch.stack(actor_gates).sum(0)>1).any():
            raise ValueError('Conflicting actor owners')
        if actors:
            visible=active.get('visible_by_track', {})
            ownership=[]
            for i in actors:
                value=visible.get(ids[i],mask[:,i]).cpu()
                if value.dtype!=torch.bool or value.shape!=(1950,) or (value & ~mask[:,i]).any():
                    raise ValueError('Invalid visible actor gate')
                ownership.append(value)
            taken=torch.stack(ownership).any(0)
            for k,(g,v) in list(gates.items()):
                if g not in actors: gates[k]=(g,v & ~taken)
            refs=[r for r in refs if r['block'] not in gates or gates[r['block']][1].any()]
            gates={k:v for k,v in gates.items() if v[1].any()}
    return [dict(cs[0],memory_references=refs),*cs[1:]],gates
