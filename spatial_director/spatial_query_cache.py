"""Bounded exact-result cache for spatial queries of one execution session."""

from collections import OrderedDict
import threading


class SpatialQueryCache:
    """A small exact key -> immutable value LRU.

    Callers cache only immutable results (numbers, booleans, tuples) and rebuild any
    mutable dictionary or set from the cached value, so one consumer can never mutate a
    result another consumer receives.
    """

    def __init__(self, max_entries=32768):
        self.max_entries = max(1, int(max_entries))
        self.entries = OrderedDict()
        self.lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key, default=None):
        with self.lock:
            if key in self.entries:
                self.entries.move_to_end(key)
                self.hits += 1
                return self.entries[key]
            self.misses += 1
            return default

    def put(self, key, value):
        with self.lock:
            if key in self.entries:
                self.entries.move_to_end(key)
                self.entries[key] = value
                return
            while len(self.entries) >= self.max_entries:
                self.entries.popitem(last=False)
                self.evictions += 1
            self.entries[key] = value

    def clear(self):
        with self.lock:
            self.entries.clear()
