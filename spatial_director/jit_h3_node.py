"""One V3 node, with optional upstream preview and no implicit queue submission."""
from io import BytesIO
import base64
import colorsys
import json
import random
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from comfy_api.latest import io
from .jit_world_data import JitWorldPacket
from .jit_h3_grounding import box_conditions, frame_groups
from .jit_h3_weights import register
from .jit_h3_regions import bind


def encode(image, fmt):
    buf = BytesIO()
    image.save(buf,format=fmt)
    return base64.b64encode(buf.getvalue()).decode('ascii')


def prepare(doc, width, height, length, descriptions_json="", background=None, preview=False):
    if doc.get('status') != 'ready':
        raise ValueError(f"JiT invalid packet: {doc.get('diagnostics')}")
    w,h,n = doc['width'],doc['height'],doc['authored_count']
    m = max(n,5)
    total = m+(5-m)%17
    requested = max(length, 5)
    requested += (5-requested) % 17
    if doc['h3_aligned_count'] != total or (length and requested != total):
        raise ValueError(f"JiT needs {total} H3 frames from {n} authored frames; length {length} normalizes to {requested}")
    W,H = width or ((w+31)//32)*32, height or ((h+31)//32)*32
    if min(W,H)<32 or W%32 or H%32 or max(W,H)>4096:
        raise ValueError("JiT requires width and height divisible by 32")
    if W*H*total*12 > 6*1024**3:
        raise ValueError("JiT control batch exceeds 6 GiB CPU memory")
    s=min(W/w,H/h)
    px,py=(W-s*w)/2,(H-s*h)/2
    labels=json.loads(descriptions_json.strip() or '{}')
    if not isinstance(labels,dict) or not all(isinstance(v,str) and v.strip() for v in labels.values()):
        raise ValueError("Expected a JSON map of track_id to label")
    tracks={t['track_id']:t for t in doc['tracks']}
    if set(labels)-set(tracks):
        raise ValueError("Unknown JiT track in labels")
    ids=sorted({o['track_id'] for f in doc['frames'] for o in f['visible']})
    if not ids or len(ids)>512:
        raise ValueError("JiT needs 1..512 visible tracks")
    lookup={key:i for i,key in enumerate(ids)}
    names=[(labels.get(k) or tracks[k]['description'] or tracks[k]['label'] or k)[:72] for k in ids]
    pics=[tracks[k]['picture_index'] for k in ids]
    rng = random.Random(42)
    offset = rng.random()
    colors = [tuple(round(c*255) for c in colorsys.hsv_to_rgb((offset+i/len(ids))%1., .72, 1.))
              for i in range(len(ids))]
    rng.shuffle(colors)
    rows,uirows=[],[]
    if background is not None and (len(background)<n or background.ndim!=4):
        raise ValueError("Preview background must cover all authored frames")
    for f in doc['frames']:
        objects=[]
        for o in sorted(f['visible'],key=lambda x:x['track_id']):
            x,y,r,b=o['box_px']
            xy=np.clip([(px+s*x)/W,(py+s*y)/H,(px+s*r)/W,(py+s*b)/H],0,1).tolist()
            objects.append(dict(track_id=o['track_id'],xyxy=xy))
        rows.append(dict(objects=objects))
        uirows.append(dict(shot=f['shot_index'],boxes=[[lookup[o['track_id']],*o['xyxy']] for o in objects]))
    rows.extend([rows[-1]]*(total-n))
    out=None if preview else np.empty((total,H,W,3),dtype=np.float32)
    planes, cuts = [],[]
    for start in range(0,total,17):
        part=rows[start:start+17]
        images,mask=box_conditions(dict(frames=part),ids,W,H,color_seed=42)
        mask=mask.numpy().reshape(-1,(W//32)*(H//32),len(ids))
        regions=np.zeros((*mask.shape[:2],9),dtype=np.bool_)
        for j,p in enumerate(pics):
            if p is not None:
                regions[:,:,p-1] |= mask[:,:,j]
        for j,group in enumerate(frame_groups(len(part))):
            if len({uirows[min(n-1,start+t)]['shot'] for t in group})>1:
                regions[j]=False
                cuts.append(start+group[0])
        planes.append(regions.reshape(-1,9))
        for j,image in enumerate(images):
            i=start+j
            if out is not None:
                np.multiply(np.asarray(image),np.float32(1/255),out=out[i],dtype=np.float32)
            if i>=n:
                continue
            image.thumbnail((480,320),Image.Resampling.NEAREST)
            uirows[i]['png']=encode(image,"PNG")
            if background is not None:
                rgb=background[i,...,:3].detach().cpu().clamp(0,1).mul(255).byte().numpy()
                bg=Image.new("RGB",image.size)
                thumb=Image.fromarray(rgb).resize((max(1,round(w*s/W*image.width)),max(1,round(h*s/H*image.height))))
                bg.paste(thumb,(round(px/W*image.width),round(py/H*image.height)))
                uirows[i]['bg']=encode(bg,'JPEG')
    view=dict(rows=uirows,names=names,pics=pics,ids=ids,colors=colors,total=total,width=W,height=H,cuts=cuts)
    return (None if preview else torch.from_numpy(out)), torch.from_numpy(np.concatenate(planes)), view


class SpatialDirectorJiTH3Adapter(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="SpatialDirectorJiTH3Adapter",display_name="SpatialDirector JiT H3 Adapter",
            category="SpatialDirector",is_output_node=True,
            inputs=[io.Custom("SPATIALDIRECTOR_JIT_WORLD_DATA").Input("jit_world_data"),
                    io.Model.Input("model",optional=True,lazy=True),
                    io.Image.Input("original_video",optional=True,lazy=True),
                    io.Image.Input("previs_frames",optional=True),
                    io.Combo.Input("mode",options=["PREVIEW","ON","OFF","TENCENT DIRECT","TENCENT H3 AV", "H3 SPATIAL AV"],default="PREVIEW"),
                    io.Float.Input("strength",default=1.,min=0.,max=1.,step=0.05),
                    io.Float.Input("picture_gain",default=1.,min=1.,max=2.,step=0.05,advanced=True),
                    io.Int.Input("width",default=0,min=0,max=4096,step=32,advanced=True),
                    io.Int.Input("height",default=0,min=0,max=4096,step=32,advanced=True),
                    io.Int.Input("length",default=0,min=0,max=4096,advanced=True),
                    io.String.Input("descriptions_json",default="",advanced=True),
                    io.Clip.Input("clip",optional=True,lazy=True),
                    io.Vae.Input("vae",optional=True,lazy=True),
                    io.Vae.Input("audio_vae",optional=True,lazy=True),
                    io.Image.Input("first_frames",optional=True,lazy=True),
                    io.Autogrow.Input("pictures",optional=True,
                        template=io.Autogrow.TemplateNames(input=io.Image.Input("picture"),
                            names=[f"picture_{i}" for i in range(1,10)],min=0)),
                    io.Model.Input("jit_base_model",optional=True),
                    io.String.Input("jit_prompt",default="",multiline=True,advanced=True),
                    io.String.Input("shot_prompts_json",default="",multiline=True,advanced=True),
                    io.Int.Input("jit_seed",default=42,min=0,max=0xffffffffffffffff,advanced=True)],
            outputs=[io.Model.Output("model",display_name="MODEL"),io.Image.Output("jit_video",display_name="JIT_VIDEO"),
                     io.String.Output("report",display_name="REPORT"),
                     io.Image.Output("jit_direct",display_name="JIT_DIRECT"),
                     io.Int.Output("authored_frames",display_name="AUTHORED_FRAMES")])

    @classmethod
    def check_lazy_status(cls, mode, model=None, original_video=None, **kw):
        if mode == "H3 SPATIAL AV":
            vals = locals().copy()
            vals.update(kw)
            return [k for k in ("model","previs_frames") if vals.get(k) is None]
        need=[]
        if mode!='PREVIEW' and model is None:
            need.append("model")
        if mode=='OFF' and original_video is None:
            need.append("original_video")
        if mode in ('TENCENT DIRECT','TENCENT H3 AV'):
            need.extend(k for k in ('clip','vae','audio_vae','first_frames') if k in kw and kw[k] is None)
        return need

    @classmethod
    def fingerprint_inputs(cls, mode=None, strength=None, **kw):
        if (mode=='ON' and strength!=0) or mode in ('TENCENT DIRECT','TENCENT H3 AV'):
            import folder_paths
            path=Path(folder_paths.models_dir)/'JiT-World'/'lora.pt'
            if path.exists():
                st=path.stat()
                return str((path,st.st_size,st.st_mtime_ns,st.st_ctime_ns))
        return 'v1'

    @classmethod
    def execute(cls,jit_world_data,mode="PREVIEW",strength=1.,picture_gain=1.,width=0,height=0,
                length=0,descriptions_json="",model=None,original_video=None,previs_frames=None,
                clip=None,vae=None,audio_vae=None,first_frames=None,pictures=None,jit_base_model=None,jit_prompt="",shot_prompts_json="",jit_seed=42):
        if mode == "H3 SPATIAL AV":
            from .h3_av_route import node_output
            return node_output(io,jit_world_data,model,previs_frames,strength,picture_gain,5)
        from comfy_execution.graph_utils import ExecutionBlocker
        if mode not in ('PREVIEW','ON','OFF','TENCENT DIRECT','TENCENT H3 AV'):
            raise ValueError("Unknown JiT mode")
        if mode!='PREVIEW' and model is None:
            raise ValueError("Connect H3 Stage 1 MODEL")
        if mode=='OFF':
            if original_video is None:
                raise ValueError("Connect previous Video 1 to original_video for OFF")
            return io.NodeOutput(model,original_video,"OFF",ExecutionBlocker(None),ExecutionBlocker(None),ui={"sd_jit":[{"status":"OFF"}]})
        if not isinstance(jit_world_data,JitWorldPacket):
            raise ValueError("Expected SpatialDirector Render JIT_WORLD_DATA")
        doc=jit_world_data.unpack()
        if mode in ('TENCENT DIRECT','TENCENT H3 AV'):
            from .jit_native_pipeline import generate, fit_av
            if mode=='TENCENT H3 AV' and any(str(k).startswith('spatialdirector.jit.') for k in getattr(model,'injections',{})):
                raise ValueError('H3 AV needs a model without JiT student; connect the original Stage 1 model')
            descriptions=json.loads(descriptions_json.strip() or '{}')
            shot_prompts=json.loads(shot_prompts_json.strip() or '{}')
            direct,av,details=generate(jit_world_data,jit_base_model or model,clip,vae,audio_vae,first_frames,jit_prompt,descriptions,seed=jit_seed,shot_prompts=shot_prompts,pictures=pictures)
            target_width,target_height=width or 832,height or 480
            _,region,view=prepare(doc,target_width,target_height,length,'',previs_frames,True)
            for i,frame in enumerate(direct):
                image=Image.fromarray(frame[..., :3].clamp(0,1).mul(255).byte().numpy())
                image.thumbnail((480,320),Image.Resampling.LANCZOS)
                view['rows'][i]['result']=encode(image,'JPEG')
            if first_frames is not None:
                view['first_frames']={}
                for i,frame in enumerate(first_frames):
                    image=Image.fromarray(frame[..., :3].detach().cpu().clamp(0,1).mul(255).byte().numpy())
                    image.thumbnail((480,320),Image.Resampling.LANCZOS)
                    view['first_frames'][str(i)]=encode(image,'JPEG')
            status=mode if details['reference_mode']=='stock' else f"{mode} · EXPERIMENTAL {details['reference_mode']}"
            view.update(status=status,digest=jit_world_data.digest)
            details.update(status=mode, inference_executed=True, visual_review='pending',
                           note='AV speech and identity depend on the downstream H3 pass.')
            out_model,out_video=ExecutionBlocker(None),ExecutionBlocker(None)
            if mode=='TENCENT H3 AV':
                out_model=model
                if picture_gain>1:
                    dims=(len(frame_groups(view['total'])),view['height'],view['width'])
                    out_model=bind(model,region,dims,picture_gain)
                out_video=fit_av(av,(doc['width'],doc['height']),target_width,target_height)
            return io.NodeOutput(out_model,out_video,json.dumps(details),direct,len(direct),ui={'sd_jit':[view]})
        video,region,view=prepare(doc,width,height,length,descriptions_json,previs_frames,mode=='PREVIEW')
        status=f"{mode} · H3 AV experimental · {len(view['ids'])} tracks"
        if mode=='PREVIEW':
            output_model,video=ExecutionBlocker(None),ExecutionBlocker(None)
        else:
            output_model=register(model,strength)
            dims=(len(frame_groups(view['total'])),view['height'],view['width'])
            output_model=bind(output_model,region,dims,picture_gain)
            status+=f" · LoRA {strength:g} · Picture ×{picture_gain:g}"
        view['status']=status
        view['digest']=jit_world_data.digest
        report=json.dumps(dict(status=status,sha=jit_world_data.digest,authored=len(view['rows']),
            frames=view['total'],tracks=dict(zip(view['ids'],view['pics'])),neutral_cuts=view['cuts'],
            warnings=doc.get('warnings'),diagnostics=doc.get('diagnostics'),
            lora_pairs_preflighted=312 if mode=='ON' and strength else 0,
            lora_injections_registered=1 if mode=='ON' and strength else 0,
            note='H3 AV experimental; native H3 sampling does not reproduce JiT DMD. Other LoRA combinations are unverified.',
            inference_verified=False),ensure_ascii=False)
        return io.NodeOutput(output_model,video,report,ExecutionBlocker(None),ExecutionBlocker(None),ui={"sd_jit":[view]})
