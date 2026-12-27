"""One visible Picture owner per pixel. No pixel colours or camera reconstruction."""
import base64
import zlib
import numpy as np

FIELD='picture_owners_z1'

def require(ok, message):
    if not ok: raise ValueError('H3 SPATIAL AV • '+message)

def actor_lookup(analysis, ids):
    from .spatial_masks import picture_ordinal
    registry=analysis.get('entity_registry')
    actors={str(e.id):picture_ordinal(e.picture) for e in getattr(registry,'entries',())
            if e.kind=='character'}
    return np.asarray([0]+[actors.get(k) or 0 for k in ids],dtype=np.uint8)

def capture(surface,lut,lookup):
    # Same physical depth test as Render. The compositing pass excludes actors from
    # foreground decoration, so decorations cannot steal a character's identity.
    return lookup[lut[surface]]

def store(actors,wall):
    require(actors.shape==wall.shape,'Raster grid mismatch')
    codes=np.where(actors!=0,actors,wall).astype('uint8',copy=False)
    return base64.b64encode(zlib.compress(codes.tobytes(),1)).decode('ascii')

def decode(raw,h,w):
    require(isinstance(raw,str) and 0<h*w<=16777216 and len(raw)<2*h*w+128,'Invalid owner payload')
    dz=zlib.decompressobj()
    data=dz.decompress(base64.b64decode(raw,validate=True),h*w+1)
    require(len(data)==h*w and dz.eof and not dz.unused_data and not dz.unconsumed_tail,
            'Invalid mask length or trailer')
    codes=np.frombuffer(data,dtype=np.uint8).reshape(h,w)
    require(codes.max()<=9,'Invalid Picture ordinal')
    return codes

def attach(packet,values):
    from .jit_world_data import freeze_packet
    doc=packet.unpack()
    if doc['status']!='ready': return packet
    for f,raw in zip(doc['frames'],values,strict=True):
        require(raw is not None, 'Missing owner map')
        f[FIELD]=raw
    return freeze_packet(doc)

def timeline(doc):
    n=doc['authored_count']
    expected=max(n,5)+(5-max(n,5))%17
    require(doc['status']=='ready' and doc['fps']==24 and n==len(doc['frames']) and n>0 and
            expected==doc['h3_aligned_count'],'Invalid timeline or missing H3 padding')
    spans=[]; i=0
    while i<expected:
        j=i+(1,4,4,4,4)[len(spans)%5]
        ids=tuple(min(t,n-1) for t in range(i,j))
        shots={doc['frames'][t]['shot_index'] for t in ids}
        spans.append((ids,next(iter(shots)) if len(shots)==1 else -1))
        i=j
    require(i==expected,'H3 frame grid mismatch')
    return spans

def families(doc):
    types={}
    for t in doc['tracks']:
        p=t.get('picture_index')
        k=t['kind']
        if not p or k not in ('character','wall') or not t.get('present',True): continue
        require(p not in types or (k=='wall' and types[p]=='wall'),
                f'Conflicting Picture {p} bindings')
        types[p]=k
    require(types,'No bound characters or walls')
    return types

def _axis(n,g):
    # Exact fractional overlap of pixel bins and target cells, including noninteger scale.
    edge=np.linspace(0,n,g+1,dtype=np.float64)[:,None]
    bins=np.clip(edge-np.arange(n),0,1)
    return np.diff(bins,axis=0).astype(np.float32)*(g/n)

def regions(doc,gh,gw):
    """Output [T*gh*gw,9] occupation with no competing actors in the same patch."""
    import torch
    spans=timeline(doc); kinds=families(doc)
    h,w=doc['height'],doc['width']
    require(gh>0 and gw>0 and 0<h*w<=16777216,'Invalid grid')
    left,right=_axis(h,gh),_axis(w,gw).T
    # Batch over 1..4 adjacent frames. Bound CPU memory even on a long shot.
    slots=np.zeros((len(spans),gh,gw,9),np.float32)
    present=set()
    last_raw=None
    for z,(ids,shot) in enumerate(spans):
        for i in ids:
            raw=doc['frames'][i].get(FIELD)
            require(raw is not None,'Missing owner masks. Refresh the patched Render cache.')
            if raw!=last_raw:
                pixels=decode(raw,h,w)
                last_raw=raw
                last=np.zeros((gh,gw,9),np.float32)
                # Reduce each binary map by its integral to avoid a full H*W*9 allocation.
                for p in np.unique(pixels):
                    if not p: continue
                    require(int(p) in kinds,'Owner is absent from the binding registry')
                    present.add(int(p))
                    if shot>=0:
                        last[:,:,p-1]=np.einsum('ij,jk->ik',np.einsum('ij,jk->ik',left,pixels==p),right)
                    else:
                        last_raw=None
            if shot>=0: slots[z]+=last/len(ids)
    raw=torch.from_numpy(slots.reshape(-1,9)).clamp(0,1)
    # A mixed temporal patch is never assigned to either side of an edit.
    types=torch.tensor([kinds.get(p)=='character' for p in range(1,10)])
    parts=raw*types.float()
    best,owner=parts.max(-1)
    runner=parts.topk(2,-1).values[:,1]
    trusted=(best>=.025)&((best-runner)>=.015)
    weights=torch.zeros_like(raw)
    weights.scatter_(1,owner[:,None],(trusted*(best/.45).clamp(0,1).sqrt())[:,None])
    weights+=raw*(~types).float()*(best<.025)[:,None]
    cuts=torch.tensor([j for _,j in spans])
    return weights,cuts,kinds,present
