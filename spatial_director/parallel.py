"""Bounded, ordered CPU work for one render execution."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor


def ordered_map(function, items, workers):
    if workers <= 1:
        yield from map(function, items)
        return
    iterator = iter(items)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='spatial-render') as pool:
        pending = deque()
        for _ in range(workers * 2):
            try:
                pending.append(pool.submit(function, next(iterator)))
            except StopIteration:
                break
        while pending:
            yield pending.popleft().result()
            try:
                pending.append(pool.submit(function, next(iterator)))
            except StopIteration:
                pass
