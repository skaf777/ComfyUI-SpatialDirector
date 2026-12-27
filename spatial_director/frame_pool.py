"""Execution-scoped worker processes for independent previs and analysis frames.

Python threads cannot compute frames in parallel: they hold one interpreter lock and small
NumPy calls make them wait for each other. Every worker here is a separate interpreter running
``frame_worker.py``. It never imports ComfyUI or torch and receives plain pickled scene data.

A worker failure is never fatal: the caller computes the remaining frames itself.
"""

from contextlib import contextmanager
from contextvars import ContextVar
import os
from pathlib import Path
import pickle
import queue
import struct
import subprocess
import sys
import threading
import warnings

WORKERS_ENV = 'SPATIALDIRECTOR_WORKERS'
MAX_WORKERS = 16
MIN_ITEMS = 24
_active = ContextVar('spatialdirector_frame_pool', default=None)


def active_pool():
    return _active.get()


def default_workers():
    value = os.environ.get(WORKERS_ENV, '').strip()
    if value.isdigit():
        return int(value)
    # Half of the logical processors is one worker per physical core.
    return min(MAX_WORKERS, (os.cpu_count() or 1) // 2)


def write_message(stream, data):
    stream.write(struct.pack('<Q', len(data)))
    stream.write(data)
    stream.flush()


def read_message(stream):
    header = stream.read(8)
    if len(header) != 8:
        raise EOFError('worker stream closed')
    size = struct.unpack('<Q', header)[0]
    data = stream.read(size)
    if len(data) != size:
        raise EOFError('worker stream closed')
    return data


def _dumps(value):
    return pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)


class FramePool:
    def __init__(self, workers=None):
        self.workers = default_workers() if workers is None else workers
        self.processes = []
        self.failed = self.workers < 2

    def start(self):
        """Launch the interpreters early, so they load while the caller plans the cameras."""
        if self.failed or self.processes:
            return
        environment = dict(os.environ)
        for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
            environment[name] = '1'
        flags = 0
        if os.name == 'nt':
            flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
        setup = _dumps({'package': __package__, 'root': str(Path(__file__).resolve().parent.parent),
                        'sys_path': [str(item) for item in sys.path]})
        try:
            for _ in range(self.workers):
                process = subprocess.Popen(
                    [sys.executable, str(Path(__file__).with_name('frame_worker.py'))],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    env=environment, creationflags=flags)
                self.processes.append(process)
                write_message(process.stdin, setup)
        except Exception as exc:
            self._fail(exc)

    def _fail(self, error):
        if not self.failed:
            self.failed = True
            warnings.warn('SpatialDirector: parallel workers stopped, continuing on one core: '
                          f'{error}', RuntimeWarning)

    def usable(self, count):
        return not self.failed and count >= MIN_ITEMS

    def map(self, job, payload, count, local):
        """Yield ``job`` results for items ``0..count-1`` in order.

        ``local(index)`` computes one item in this process and is used for whatever the
        workers did not deliver. A genuine scene error is therefore raised here, unchanged.
        """
        self.start()
        try:
            opening = _dumps(('open', job, payload))
        except Exception as exc:
            self._fail(exc)
        if self.failed:
            yield from map(local, range(count))
            return
        pending = queue.SimpleQueue()
        for index in range(count):
            pending.put(index)
        finished = queue.SimpleQueue()

        def serve(process):
            try:
                write_message(process.stdin, opening)
                while True:
                    try:
                        index = pending.get_nowait()
                    except queue.Empty:
                        break
                    write_message(process.stdin, _dumps(('item', index)))
                    ok, value = pickle.loads(read_message(process.stdout))
                    if not ok:
                        raise RuntimeError(value)
                    finished.put((index, value))
                finished.put((None, None))
            except Exception as exc:
                finished.put((None, exc))

        for process in self.processes:
            threading.Thread(target=serve, args=(process,), daemon=True,
                             name='spatial-frame-pool').start()
        running = len(self.processes)
        ready = {}
        for index in range(count):
            while index not in ready and running and not self.failed:
                done, value = finished.get()
                if done is not None:
                    ready[done] = value
                    continue
                running -= 1
                if value is not None:
                    self._fail(value)
            yield ready.pop(index) if index in ready else local(index)

    def close(self):
        for process in self.processes:
            try:
                process.kill()
            except OSError:
                pass
        for process in self.processes:
            process.wait()
            for stream in (process.stdin, process.stdout):
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass
        self.processes = []
        self.failed = True


@contextmanager
def pool_session(enabled=True):
    pool = FramePool() if enabled else None
    token = _active.set(pool)
    try:
        yield pool
    finally:
        _active.reset(token)
        if pool is not None:
            pool.close()
