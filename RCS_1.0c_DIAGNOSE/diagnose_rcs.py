"""Read-only probe of the actual installed RCS serializer with the same take."""
from pathlib import Path
import sys, json, traceback, warnings, hashlib, io, contextlib

root = Path(sys.argv[1]).resolve()
fixture = Path(__file__).with_name('registry.json')
report = Path(__file__).with_name('RCS_DIAGNOSTIC.txt')
log = io.StringIO()

def run():
    warnings.simplefilter('always')
    print('Python:', sys.executable)
    print('Repository:', root)
    sys.path.insert(0, str(root))
    sys.path.insert(1, str(root.parent.parent))
    for name in ('resolved_cinematic_scene.py', 'rcs_shot_projection.py', 'rcs_projection_bridge.py', 'previs_cache.py'):
        f = root / 'spatial_director' / name
        b = f.read_bytes()
        print(name, hashlib.sha256(b).hexdigest())
    from spatial_director.semantic_v2.facts import registry_from_json
    from spatial_director.resolved_cinematic_scene import serialize
    print('Serializer:', sys.modules[serialize.__module__].__file__)
    payload = json.loads(fixture.read_text(encoding='utf-8-sig'))
    registry = registry_from_json(payload['registry'])
    print('Registry:', len(registry.facts), 'facts,', len(registry.shots), 'shots')
    # The node itself retries with registry-only arguments after any full-state failure.
    # This reproduces that fallback without GPU, workflow changes or the live server.
    result = serialize(registry, original_take=registry.author_text,
                       storyboard_text=registry.author_text)
    print('Output length:', len(result.text))
    print('First line:', result.text.splitlines()[0] if result.text else '(empty)')
    print('Diagnostics:', result.diagnostics)
    if not result.text.strip():
        raise RuntimeError('Serializer returned an empty RCS')
    print('REGISTRY_ONLY_PASS: live analysis/compact and UI/cache paths remain untested.')

with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
    try:
        run()
    except Exception:
        print('REGISTRY_ONLY_FAIL:')
        traceback.print_exc()
result = log.getvalue()
report.write_text(result, encoding='utf-8')
print(result)
print('Report:', report)
