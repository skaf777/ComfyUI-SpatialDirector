"""Run: python test_direct_template.py path/to/latest.json [older.json ...]"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spatial_director.semantic_v2.direct_template import DirectTemplate, compile_direct_geometry, visibility_state


def check(p):
    with open(p, encoding='utf-8-sig') as f:
        data = json.load(f)
    before = copy.deepcopy(data)
    result = compile_direct_geometry(data)
    assert data == before, 'Input mutated'
    assert result == compile_direct_geometry(data), 'Nondeterministic output'
    r = data['registry']
    assert len(result['shots']) == len(r['shots'])
    assert len(result['speech']) == len(r['speech'])
    for event, src in zip(result['speech'], sorted(r['speech'], key=lambda e: e['start_s'])):
        assert event['actor_id'] == src['actor_id']
        assert event['start_s'] == src['start_s'] and event['end_s'] == src['end_s']
        assert f"<d>[{src['language']}] {src['text']}</d>" in event['text']
    modified = copy.deepcopy(data)
    modified['registry']['author_text'] = 'Every character faces south. Everyone walks away.'
    assert result == compile_direct_geometry(modified), 'Free prose entered geometry renderer'
    if data['sha256'] == '9d32070174a14da669a106647bd0fe312befc6b4fd6f46b584eba36c9e029d37':
        f = {f['fact_id']: f for f in r['facts']}
        assert visibility_state(f['f_0435']) == 'UNKNOWN'
        assert 'Chara (<Picture 2>) stands along the north side' in result['world']
        assert 'faces west with the torso' in next(x for x in result['world'].splitlines() if x.startswith('Chara '))
        assert 'faces east with the torso' in next(x for x in result['world'].splitlines() if x.startswith('Tair '))
        s2 = result['shots']['shot_02']; s3 = result['shots']['shot_03']
        assert 'Niza is outside the frame' not in s2
        assert 'camera movement takes Niza out of frame' in s2
        assert 'Tair passes behind' not in s3
        assert 'narrows from 52° to 50°' in result['shots']['shot_01']
        assert 'narrows from 30° to 29°' in s2 and 'narrows from 30° to 29°' in s3
        # Inject previously verified opening relation as test adapter, NOT a new visibility computation.
        opening = 'obj_d08e4aaf866b'; wall = 'obj_a4a3e0494d81'; console = 'obj_cfa2d2446129'
        links = {'shot_02': [(opening, [wall, console])]}
        with_link = compile_direct_geometry(data, opening_links=links)
        assert 'Through South open passage to technical room (<Picture 6>)' in with_link['shots']['shot_02']
        assert with_link['shots']['shot_03'] == s3
        # A conflicting singleton must be rejected, never selected by input order.
        conflict = copy.deepcopy(data)
        dup = copy.deepcopy(f['f_0118']); dup['fact_id'] = 'test_conflict'; dup['value']['body_direction'] = 'south'
        conflict['registry']['facts'].append(dup)
        try:
            compile_direct_geometry(conflict)
        except ValueError as e:
            assert 'Conflicting body_orientation' in str(e)
        else:
            raise AssertionError('Conflicting orientation accepted')
    print(f"PASS: {p} ({len(r['facts'])} facts, {len(r['shots'])} shots)")
    return result


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for p in sys.argv[1:]:
        check(p)
