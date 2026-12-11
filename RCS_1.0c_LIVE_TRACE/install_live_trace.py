"""Temporary local RCS tracing, independent of geometry and SKILL."""
from pathlib import Path
import argparse, ast, shutil

HELPER = '''
# Temporary RCS live trace; removed by RESTORE.bat.
from pathlib import Path as _RCSPath
import traceback as _rcs_traceback
_RCS_ROOT = _RCSPath(__file__).resolve().parent.parent
_RCS_LOG = _RCS_ROOT / 'RCS_LIVE_DIAGNOSTIC.txt'
_RCS_TEXT = _RCS_ROOT / 'RCS_LIVE_OUTPUT.txt'

def _rcs_note(message, reset=False):
    message = str(message)
    print('[RCS LIVE] ' + message, flush=True)
    try:
        with _RCS_LOG.open('w' if reset else 'a', encoding='utf-8') as stream:
            stream.write(message + '\\n')
    except OSError as exc:
        print('[RCS LIVE] Cannot write log: ' + str(exc), flush=True)

'''

def once(s, old, new):
    if s.count(old) != 1:
        raise ValueError('Marker missing or ambiguous: ' + old[:130])
    return s.replace(old, new, 1)

def rewrite(s):
    s=once(s, 'CATEGORY = "SpatialDirector"', HELPER+'CATEGORY = "SpatialDirector"')
    s=once(s, '        from .raster_backend import active_performance, track_cache\n', '        from .raster_backend import active_performance, track_cache\n        _rcs_note("Render entered: " + __file__, reset=True)\n        try:\n            _RCS_TEXT.unlink(missing_ok=True)\n        except OSError as exc:\n            _rcs_note("Cannot remove stale output: " + str(exc))\n')
    s=once(s, '                return cached\n        trace.cache_miss(cache_key)', '                _rcs_note("Bypassing final result cache for live diagnosis")\n        trace.cache_miss(cache_key)')
    s=once(s, '            spatial_facts_json = dump_contract(contract_from_registry(registry))', '            spatial_facts_json = dump_contract(contract_from_registry(registry))\n            _rcs_note(f"Registry built: {len(registry.facts)} facts, {len(registry.shots)} shots")')
    s=once(s, '        except Exception as exc:\n            # The legacy outputs', '        except Exception as exc:\n            _rcs_note("Registry failure:\\n" + _rcs_traceback.format_exc())\n            # The legacy outputs')
    s=once(s, '            except Exception:\n                pass\n        if registry is not None:', '            except Exception:\n                _rcs_note("Registry retry failed:\\n" + _rcs_traceback.format_exc())\n        if registry is not None:')
    s=once(s, '                from .resolved_cinematic_scene import serialize as resolved_scene\n', '                from .resolved_cinematic_scene import serialize as resolved_scene\n                _rcs_note("Serializer: " + str(resolved_scene.__code__.co_filename))\n                _rcs_note(f"Full-state call: original_take={len(original_take) if original_take else 0}, storyboard={len(base[\'prompt\']) if base[\'prompt\'] else 0}")\n')
    s=once(s, '                resolved_cinematic_scene = rcs.text\n                if rcs.diagnostics:', '                resolved_cinematic_scene = rcs.text\n                _rcs_note(f"Full-state result: {len(resolved_cinematic_scene)} characters")\n                if rcs.diagnostics:')
    s=once(s, '                first_error = f\'{type(exc).__name__}: {exc}\'\n', '                first_error = f\'{type(exc).__name__}: {exc}\'\n                _rcs_note("Full-state failure:\\n" + _rcs_traceback.format_exc())\n')
    s=once(s, '                    resolved_cinematic_scene = rcs.text\n                    warnings.warn', '                    resolved_cinematic_scene = rcs.text\n                    _rcs_note(f"Registry-only retry result: {len(resolved_cinematic_scene)} characters")\n                    warnings.warn')
    s=once(s, '                    rcs_failed = True\n                    warnings.warn', '                    rcs_failed = True\n                    _rcs_note("Registry-only retry failure:\\n" + _rcs_traceback.format_exc())\n                    warnings.warn')
    s=once(s, '        output = io.NodeOutput(compact, base["camera_json"], text, base["report"], base["frames"],', '        _rcs_note(f"RCS before NodeOutput: {len(resolved_cinematic_scene)} characters")\n        if resolved_cinematic_scene.strip():\n            try:\n                _RCS_TEXT.write_text(resolved_cinematic_scene, encoding="utf-8")\n                _rcs_note("RCS saved locally: " + str(_RCS_TEXT))\n            except OSError as exc:\n                _rcs_note("Cannot write output: " + str(exc))\n        output = io.NodeOutput(compact, base["camera_json"], text, base["report"], base["frames"],')
    s=once(s, '        if not rcs_failed:\n            PREVIS_RESULT.put(cache_key, output)', '        _rcs_args = getattr(output, "args", None)\n        _rcs_note("NodeOutput slot 8: " + (str(len(_rcs_args[8])) if _rcs_args is not None and len(_rcs_args) >= 9 and isinstance(_rcs_args[8], str) else "unavailable"))\n        if not rcs_failed:\n            PREVIS_RESULT.put(cache_key, output)')
    ast.parse(s)
    return s

def main():
    p=argparse.ArgumentParser();p.add_argument('repository',type=Path);p.add_argument('--restore',action='store_true');a=p.parse_args()
    f=a.repository.resolve()/'spatial_director'/'nodes.py';b=f.with_suffix('.py.rcs_live.bak')
    if a.restore:
        if not b.exists(): raise SystemExit('No backup found. Nothing modified.')
        shutil.copy2(b,f);b.unlink();print('Original nodes.py restored. Restart ComfyUI.');return
    if b.exists(): raise SystemExit('Live trace already installed. No files modified.')
    s=f.read_text(encoding='utf-8-sig');new=rewrite(s)
    shutil.copy2(f,b)
    try:f.write_text(new,encoding='utf-8',newline='\n')
    except Exception:shutil.copy2(b,f);b.unlink();raise
    print('Live trace installed. Restart ComfyUI and run the same take once.')
    print('Report: '+str(f.parent.parent/'RCS_LIVE_DIAGNOSTIC.txt'))

if __name__=='__main__':main()
