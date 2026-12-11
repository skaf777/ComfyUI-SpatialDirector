"""Install the tested replacement for RCS shot realization. Python 3, no dependencies.
Usage: python install_rcs_projection.py "path/to/ComfyUI-SpatialDirector"
       python install_rcs_projection.py "path/to/ComfyUI-SpatialDirector" --restore
Does not publish, modify workflow connections, or touch fixtures.
"""
import argparse
import ast
import hashlib
from pathlib import Path
import shutil

EXPECTED_RCS_BLOB='8f6cbabcd6302961cd44a3d1ef60ef28bb75874d'
START='        realizer.fragments = []\n        realizer._camera(shot.shot_id)'
END='        # Authored performance: structured speech first, then timed take'
WORLD_MARK="    lines.append('STAGING: At take start: ' + (' '.join(staging_text)"
WORLD_END="    lines += ['', '[SHOTS]']"


def once(text,a,b):
    if text.count(a)!=1:raise ValueError('Expected source marker not found exactly once: '+a[:120])
    return text.replace(a,b,1)


def git_blob(data):return hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()


def rewrite(source):
    source=once(source,"def _task_line(video, has_speech, has_performance):", "def _task_line(video, has_audio_reference, has_performance):")
    source=once(source,"else 'the structure reference'", "else 'the resolved scene card'")
    source=once(source,"(' + audio reference' if has_speech else '')", "(' + audio reference' if has_audio_reference else '')")
    source=once(source,"_task_line(video, bool(registry.speech), bool(original_take))", "_task_line(video, bool(audio.get('number')), bool(original_take))")
    source=once(source,"             f'Pictures define appearance; {reference} defines actual spatial and cinematic structure.',", "             f'Pictures define appearance; {reference} specifies the spatial and cinematic structure.',")
    source=once(source,"lines = ['RESOLVED CINEMATIC SCENE v1.0a',", "lines = ['RESOLVED CINEMATIC SCENE v1.0b',")
    source=once(source,"        elif description and not description.rstrip().endswith('.'):\n", "        elif proxy:\n            description = f'{proxy} proxy in the structural preview (identity only; no video reference assigned). {description}'\n        elif description and not description.rstrip().endswith('.'):\n")
    # The source author description remains available for aesthetics only; the geometry is resolved separately.
    source=once(source,"    lines.append('ENVIRONMENT: ' + environment_line)", "    lines.append('ENVIRONMENT: Authored appearance only; all physical placement and orientation are resolved by the following WORLD and SHOT sections. ' + environment_line)")
    if source.count(WORLD_MARK)!=1 or source.count(WORLD_END)!=1:raise ValueError('world markers changed')
    a=source.index(WORLD_MARK);b=source.index(WORLD_END,a)
    source=source[:a]+'''    from .rcs_projection_bridge import make_projection
    projection = make_projection(registry, realizer, analysis)
    world_claims = projection.staging()
    staging = ' '.join(claim.text for claim in world_claims)
    if characters and not moving_ids:
        staging += ' No resolved station change is recorded during the take.'
    staging += ' Torso orientation is independent of head turns and gaze.'
    lines.append('STAGING: At take start: ' + staging)
    trace.extend(('world_station', claim.facts) for claim in world_claims)
''' +source[b:]
    if source.count(START)!=1 or source.count(END)!=1:raise ValueError('shot realization markers changed')
    a=source.index(START);b=source.index(END,a)
    source=source[:a]+'''        # Geometry is realized once directly from the existing typed fact registry.
        # Do not concatenate old Realizer cast/composition fragments or derive occlusion from side.
        card_lines, card_claims, visible_ids = projection.shot(
            shot.shot_id, support_id, realizer.opening_links(shot.shot_id))
        lines.extend(card_lines)
        trace.extend((claim.kind + ':' + shot.shot_id, claim.facts) for claim in card_claims)
''' +source[b:]
    source=once(source,"    lines.append('[/AUDIO]')\n    return ResolvedScene(","    lines.append('[/AUDIO]')\n    diagnostics.extend(projection.diagnostics)\n    return ResolvedScene(")
    ast.parse(source)
    return source


def main():
    p=argparse.ArgumentParser();p.add_argument('repository',type=Path);p.add_argument('--restore',action='store_true');p.add_argument('--allow-modified-source',action='store_true',help='Only if an expert has verified the newer source markers.');args=p.parse_args()
    root=args.repository.resolve();folder=root/'spatial_director';rcs=folder/'resolved_cinematic_scene.py';cache=folder/'previs_cache.py'
    backups={rcs:rcs.with_suffix('.py.rcs10a.bak'),cache:cache.with_suffix('.py.rcs10a.bak')}
    modules=('rcs_shot_projection.py','rcs_projection_bridge.py')
    if args.restore:
        for original,bak in backups.items():
            if not bak.exists():raise SystemExit(f'Backup not found: {bak}')
        for original,bak in backups.items():shutil.copy2(bak,original)
        for name in modules:(folder/name).unlink(missing_ok=True)
        print('Original RCS restored. Restart ComfyUI.');return
    if not rcs.exists() or not cache.exists():raise SystemExit('Not a SpatialDirector repository: '+str(root))
    data=rcs.read_bytes();canonical=data.replace(b'\r\n',b'\n')
    if git_blob(canonical)!=EXPECTED_RCS_BLOB and not args.allow_modified_source:
        raise SystemExit('Installation stopped: resolved_cinematic_scene.py is not the inspected 80bb1ec version. No files modified.')
    text=canonical.decode('utf-8');new= rewrite(text)
    cache_text=cache.read_text(encoding='utf-8');new_cache=once(cache_text,'VERSION = 15','VERSION = 16');ast.parse(new_cache)
    if any(bak.exists() for bak in backups.values()):raise SystemExit('Backup already exists; stop to avoid overwriting it.')
    for name in modules:
        if (folder/name).exists():raise SystemExit(f'Module already exists: {name}')
        ast.parse((Path(__file__).parent/name).read_text(encoding='utf-8'))
    # All checks run before modifying files.
    for original,bak in backups.items():shutil.copy2(original,bak)
    try:
        for name in modules:shutil.copy2(Path(__file__).parent/name,folder/name)
        rcs.write_text(new,encoding='utf-8',newline='\n');cache.write_text(new_cache,encoding='utf-8',newline='\n')
    except Exception:
        for original,bak in backups.items():shutil.copy2(bak,original)
        for name in modules:(folder/name).unlink(missing_ok=True)
        raise
    print('RCS 1.0b installed. Restart ComfyUI; existing connections and SKILL remain unchanged.')

if __name__=='__main__':main()
