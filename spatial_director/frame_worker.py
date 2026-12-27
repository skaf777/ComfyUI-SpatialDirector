"""Worker process of ``frame_pool.py``. Started as a script, never imported by ComfyUI."""

import os
import pickle
import struct
import sys


def main():
    if os.name == 'nt':
        import msvcrt
        msvcrt.setmode(sys.stdin.fileno(), os.O_BINARY)
        msvcrt.setmode(sys.stdout.fileno(), os.O_BINARY)
    source = sys.stdin.buffer
    # Keep the protocol stream private: a stray print must not corrupt it.
    target = os.fdopen(os.dup(sys.stdout.fileno()), 'wb')
    sys.stdout = sys.stderr

    def receive():
        header = source.read(8)
        if len(header) != 8:
            raise SystemExit
        return pickle.loads(source.read(struct.unpack('<Q', header)[0]))

    setup = receive()
    sys.path[:] = setup['sys_path']
    # The pickled classes carry the package name ComfyUI gave this node pack.
    package = setup['package']
    parent = package.rpartition('.')[0]
    if parent:
        import types
        parts = parent.split('.')
        for end in range(1, len(parts) + 1):
            module = types.ModuleType('.'.join(parts[:end]))
            module.__path__ = [setup['root']]
            sys.modules[module.__name__] = module
    else:
        sys.path.insert(0, setup['root'])
    import importlib
    jobs = importlib.import_module(package + '.frame_jobs')

    calculate, error = None, None
    while True:
        message = receive()
        if message[0] == 'open':
            try:
                calculate, error = jobs.open_job(message[1], message[2]), None
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
            continue
        try:
            answer = (False, error) if error else (True, calculate(message[1]))
            data = pickle.dumps(answer, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as exc:
            data = pickle.dumps((False, f'{type(exc).__name__}: {exc}'))
        target.write(struct.pack('<Q', len(data)))
        target.write(data)
        target.flush()


if __name__ == '__main__':
    main()
