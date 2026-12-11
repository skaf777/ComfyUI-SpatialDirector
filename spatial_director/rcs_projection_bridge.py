"""Adapter to the existing Render, used only by the RCS output.
No extra nodes, no new connections, no change to global fact exports.
"""
import math
from .semantic_v2.facts import registry_to_json
from .rcs_shot_projection import Projection
from .projection import pose_from_frame
from .unified_spatial_facts import projected_axis


def _axis_fact(shot_id,key,value):
    near,far=value['near'],value['far'];dx,dy=value['screen_dx'],value['screen_dy']
    orientation=('horizontal' if abs(dy)<=.25*abs(dx) else 'vertical' if abs(dx)<=.25*abs(dy) else 'diagonal')
    return {'fact_id':f'rcs_axis:{shot_id}:{key}', 'predicate':'screen_axis','subject_id':key,'shot_id':shot_id,
            'source':'existing Render projected_axis','certainty':'projected_unconfirmed',
            'value':{'axis_kind':'inside' if value.get('frame_runs') else 'outside',
                     'near_x':float(near[0]),'near_y':float(near[1]),'far_x':float(far[0]),'far_y':float(far[1]),
                     'orientation':orientation,'screen_direction':('screen_right' if dx>0 else 'screen_left') if abs(dx)>.02 else None,
                     'depth_direction':'recedes' if value['depth_delta_m']>0 else 'approaches' if value['depth_delta_m']<0 else 'level',
                     'entirely_off_frame':not bool(value.get('frame_runs'))}}


def make_projection(registry,realizer,analysis):
    data=registry_to_json(registry)
    labels={e.source_id:realizer.name(e.source_id) for e in registry.entities}
    # Keep wall reference IDs, rather than describing every wall segment as a separate room.
    walls={}
    for e in registry.entities:
        if e.kind!='wall':continue
        n=realizer._wall_name(e);pic=realizer._wall_picture(e)
        walls[e.source_id]=n+(f' (<Picture {pic}>)' if pic is not None else '')
    # The old registry emits screen_axis only for the nearest camera anchor. For the
    # RCS, recover the principal station/support axes from the SAME shared projection
    # function at the actual opening frame, without changing the shared registry.
    wanted={f['value']['parent_id'] for f in data['facts'] if f.get('shot_id') is None and (
            f['predicate']=='relative_position' and f['value'].get('relation')=='station' or
            f['predicate']=='support' and f['value'].get('relation')=='supported_on_top')}
    wanted.discard(None)
    present={(f.get('shot_id'),f['subject_id']) for f in data['facts'] if f['predicate']=='screen_axis'}
    anchor_poses={}
    if analysis:
        aspect=analysis.get('aspect') or 1.6
        for view in analysis.get('shots',()):
            frames=view.get('frames') or ();shot=view['shot'].shot_id
            if not frames:continue
            frame=frames[0];pose=pose_from_frame(frame)
            if pose is None:continue
            actual={e.key:e for e in frame.get('scene_entities') or analysis.get('entities',())}
            for key in sorted(wanted):
                e=actual.get(key)
                if e is None:continue
                anchor_poses[(shot,key)]={'x_m':float(e.center[0]),'y_m':float(e.center[1]),'z_m':float(e.center[2]),
                                         'width_m':2*float(e.half[0]),'depth_m':2*float(e.half[2]),'height_m':2*float(e.half[1]),
                                         'yaw_deg':math.degrees(math.atan2(e.forward[0],e.forward[2]))%360}
                if (shot,key) not in present:
                    axis=projected_axis(pose,e,aspect,'shot initial frame')
                    if axis is not None:
                        data['facts'].append(_axis_fact(shot,key,axis.value));present.add((shot,key))
    return Projection(data,labels,realizer.subject_numbers(),walls,anchor_poses)
