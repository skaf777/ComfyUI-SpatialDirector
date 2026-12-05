"""Compare uncached CPU and CUDA node executions on the available LAB-03 packet."""

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.dirname(__file__), os.path.dirname(os.path.dirname(ROOT))]

import numpy as np
from test_compiler import Lab03Compiler
from scene_fixtures import storyboard
from spatial_director import nodes
from spatial_director.previs_cache import ResultCache


def run():
    Lab03Compiler.setUpClass()
    lab = Lab03Compiler()
    story = storyboard(lab.camera(), prompt=lab.prompt)
    scene_json = json.dumps(lab.scene)
    results = []
    for label, gpu in (('CPU', False), ('CUDA first', True), ('CUDA warm', True)):
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = (ResultCache() for _ in range(3))
        start = time.perf_counter()
        result = nodes.SpatialDirectorRender.execute(story, scene_json, 10, gpu_acceleration=gpu)
        elapsed = time.perf_counter() - start
        results.append((label, elapsed, result))
        print(f'{label}: {elapsed:.3f} s', flush=True)
        if gpu:
            cpu = results[0][2]
            print('COMPILER_INPUT equal:', cpu.args[5] == result.args[5], flush=True)
            print('PREVIS equal:', np.array_equal(cpu.args[4].numpy(), result.args[4].numpy()), flush=True)
            print('Other text outputs equal:', all(cpu.args[i] == result.args[i] for i in (0, 1, 2, 3, 6)), flush=True)
    print(f'Warm speedup: {results[0][1] / results[2][1]:.3f}x', flush=True)


if __name__ == '__main__':
    run()
