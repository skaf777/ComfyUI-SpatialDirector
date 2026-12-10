"""Generate the Director Compiler integration fixture from the saved LAB-03 take.

Writes fixtures/director_spatial_facts.json and fixtures/director_rcs.txt from one
Render call so both inputs describe exactly the same take.
"""
import json
import sys
from pathlib import Path

R = r'D:/ComfyUI-torch2.9-cu130-cp313-v1.2/ComfyUI'
N = R + '/custom_nodes/ComfyUI-SpatialDirector'
sys.path[:0] = [N, N + '/tests', R]
from spatial_director.packet import parse_packet, packet_duration, resolved_scene_json
from spatial_director.nodes import SpatialDirectorRender

root = Path(N)
original = (root / 'fixtures/original_take.txt').read_text(encoding='utf-8')
story = (root / 'fixtures/adapted_storyboard.txt').read_text(encoding='utf-8')
packet, scene, _ = parse_packet(original)
result = SpatialDirectorRender.execute(
    story, resolved_scene_json(scene), packet_duration(packet), original_take=original,
    reference_metadata=json.dumps({'video': {'number': 1}}, ensure_ascii=False))
facts = result.args[7]
rcs = result.args[8]
if not facts or not rcs:
    raise SystemExit('Render did not produce both outputs')
(root / 'fixtures/director_spatial_facts.json').write_text(facts, encoding='utf-8')
(root / 'fixtures/director_rcs.txt').write_text(rcs, encoding='utf-8')
contract = json.loads(facts)
print('facts', len(contract['registry']['facts']), 'shots', len(contract['registry']['shots']),
      'speech', len(contract['registry']['speech']), 'rcs chars', len(rcs))

