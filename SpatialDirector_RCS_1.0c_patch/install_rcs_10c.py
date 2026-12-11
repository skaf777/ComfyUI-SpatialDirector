"""Update only the installed RCS 1.0b layer. No network, no private fixtures."""
from pathlib import Path
import argparse, ast, hashlib, shutil

MODULE_HASH='44455aa17c77e0cfcf10cef3f8d98753fc79e9b45ed85821de9ea5ccde2fd0aa'
FILES=('resolved_cinematic_scene.py','rcs_shot_projection.py','previs_cache.py')

def once(s,a,b):
    if s.count(a)!=1:raise ValueError('Expected exactly one installed marker: '+a[:120])
    return s.replace(a,b,1)

def rewrite(s):
    s=once(s,"RESOLVED CINEMATIC SCENE v1.0b", "RESOLVED CINEMATIC SCENE v1.0c")
    # The existing projection is constructed before its first use in WORLD.
    construction='    from .rcs_projection_bridge import make_projection\n    projection = make_projection(registry, realizer, analysis)\n'
    s=once(s,construction,'')
    s=once(s,'    realizer._world()\n    world_fragments = list(realizer.fragments)',construction+'    realizer._world()\n    world_fragments = list(realizer.fragments)')
    # Keep the existing wall extent, wall groups, and room extent. Replace only
    # the alphabetical wall inventory by physically ordered, distinct walls.
    marker="        if fragment.template_id in ('world_extent_v1', 'wall_groups_v1', 'wall_equipment_v1'):"
    s=once(s,marker,"        if fragment.template_id == 'wall_equipment_v1' and projection.wall_equipment():\n            continue\n"+marker)
    marker="    room_extent = _room_extent_text(registry, realizer, support_id, support_box, support_label)"
    s=once(s,marker,"    ordered_walls = projection.wall_equipment()\n    if ordered_walls:\n        lines[-1] += ' ' + ' '.join(claim.text for claim in ordered_walls)\n        trace.extend(('wall_equipment_order', claim.facts) for claim in ordered_walls)\n"+marker)
    marker="    world_claims = projection.staging()"
    s=once(s,marker,"    support_details = projection.support_relations()\n    if support_details:\n        lines[-1] += ' ' + ' '.join(claim.text for claim in support_details)\n        trace.extend(('support_offset', claim.facts) for claim in support_details)\n"+marker)
    marker="        if changes:\n            lines.append('CHANGES: ' + ' '.join(changes))"
    s=once(s,marker,"        supplemental_events = projection.temporal_supplement(shot.shot_id)\n        changes.extend(claim.text for claim in supplemental_events)\n        trace.extend((claim.kind + ':' + shot.shot_id, claim.facts) for claim in supplemental_events)\n"+marker)
    s=once(s,"{k: e.label for k, e in entities.items()}, fps,","{k: projection.name(k) for k in entities}, fps,")
    s=once(s,"Authored direction (spatial wording is unverified; ","Authored performance source (requested framing and layout do not override the resolved cards; ")
    ast.parse(s)
    return s

def main():
    p=argparse.ArgumentParser();p.add_argument('repository',type=Path);p.add_argument('--restore',action='store_true');args=p.parse_args()
    root=args.repository.resolve()/'spatial_director';paths=[root/n for n in FILES];backups=[p.with_suffix('.py.rcs10b.bak') for p in paths]
    if args.restore:
        if not all(p.is_file() for p in backups):raise SystemExit('Complete 1.0b backup missing. No files modified.')
        for p,b in zip(paths,backups):shutil.copy2(b,p)
        print('RCS 1.0b restored. Restart ComfyUI.');return
    if not all(p.is_file() for p in paths):raise SystemExit('Installed 1.0b files not found. No files modified.')
    if any(p.exists() for p in backups):raise SystemExit('1.0b backup already exists. No files modified.')
    old=[p.read_bytes() for p in paths]
    if hashlib.sha256(old[1].replace(b'\r\n',b'\n')).hexdigest()!=MODULE_HASH:raise SystemExit('Projection module differs from inspected 1.0b. No files modified.')
    new=[rewrite(old[0].decode('utf-8-sig').replace('\r\n','\n')),Path(__file__).with_name('rcs_shot_projection.py').read_text(encoding='utf-8'),once(old[2].decode('utf-8-sig').replace('\r\n','\n'),'VERSION = 16','VERSION = 17')]
    for t in new:ast.parse(t)
    for p,b in zip(paths,backups):shutil.copy2(p,b)
    try:
        for p,t in zip(paths,new):p.write_text(t,encoding='utf-8',newline='\n')
    except Exception:
        for p,b in zip(paths,backups):shutil.copy2(b,p)
        raise
    print('RCS 1.0c installed. Restart ComfyUI. Keep existing SKILL and connections.')

if __name__=='__main__':main()
