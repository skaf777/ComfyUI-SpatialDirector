"""Small execution-scoped timing counters, enabled only by environment variable."""

from collections import defaultdict
from contextlib import contextmanager
import os
import threading
import time


class Performance:
    def __init__(self):
        self.enabled = os.environ.get('SPATIALDIRECTOR_PROFILE') == '1'
        self.times = defaultdict(float)
        self.counts = defaultdict(int)
        self.lock = threading.Lock()
        self.started = time.perf_counter()

    @contextmanager
    def measure(self, name):
        if not self.enabled:
            yield
            return
        start = time.perf_counter()
        try:
            yield
        finally:
            with self.lock:
                self.times[name] += time.perf_counter() - start

    def count(self, name, amount=1):
        if self.enabled:
            with self.lock:
                self.counts[name] += amount

    def add_time(self, name, seconds):
        if self.enabled:
            with self.lock:
                self.times[name] += seconds

    def report(self, peak_bytes=None):
        if not self.enabled:
            return
        print('[SpatialDirector Performance]')
        for name, value in sorted(self.times.items()):
            print(f'{name}: {value * 1000:.1f} ms')
        for name, value in sorted(self.counts.items()):
            print(f'{name}: {value}')
        if peak_bytes is not None:
            print(f'GPU pool peak: {peak_bytes / (1024 * 1024):.1f} MiB')
        print(f'Total: {(time.perf_counter() - self.started) * 1000:.1f} ms')
