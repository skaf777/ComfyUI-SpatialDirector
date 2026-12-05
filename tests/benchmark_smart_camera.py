"""Measure Smart Camera and OTS placement with the legacy and optimized ray engines."""

import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.dirname(__file__), os.path.dirname(os.path.dirname(ROOT))]

from spatial_director.camera import read_camera
from spatial_director.projection import analyze_scene
from spatial_director.ray_engine import RaySession


def measure(analyze, repeats=3):
    values = []
    for _ in range(repeats):
        start = time.perf_counter()
        analyze()
        values.append(time.perf_counter() - start)
    return statistics.median(values)


def main():
    from test_compiler import Lab03Compiler
    from scene_fixtures import storyboard

    Lab03Compiler.setUpClass()
    lab = Lab03Compiler()
    story = storyboard(lab.camera(), prompt=lab.prompt)

    def legacy():
        parsed, _ = read_camera(story)
        return analyze_scene(lab.scene, parsed, 10)

    def optimized(mode):
        def run():
            parsed, _ = read_camera(story)
            with RaySession(None, mode=mode) as session:
                result = analyze_scene(lab.scene, parsed, 10)
                if session.performance.enabled:
                    session.report()
                return result
        return run

    baseline = measure(legacy)
    optimized_cpu = measure(optimized('optimized_cpu'))
    print(f'legacy Smart Camera: {baseline:.3f} s')
    print(f'optimized CPU Smart Camera: {optimized_cpu:.3f} s')
    print(f'Smart Camera speedup: {baseline / optimized_cpu:.2f}x')

    reference = legacy()
    candidate = optimized('optimized_cpu')()
    print('camera equal:', reference['camera_document'] == candidate['camera_document'])
    print('placement status equal:',
          all(reference['placement'][key]['status'] == candidate['placement'][key]['status']
              and reference['placement'][key]['note'] == candidate['placement'][key]['note']
              for key in reference['placement']))
    print('geometry equal:',
          all(first['entities'] == second['entities']
              for first, second in zip(reference['frames'], candidate['frames'])))
    json.dumps(candidate['camera_document'])


if __name__ == '__main__':
    main()
