"""Diagnostic trace for SpatialDirector Render, driven by its DEBUG LOG input.

SpatialDirectorRender calls begin_render with the value of its DEBUG LOG widget. Off, which is the default, the
node gets a trace that hashes nothing, reads nothing and writes nothing. On, every actual execute call is
appended to cache_debug.log next to this package with the wall clock time, an sha256 of each input, which inputs
changed since the previous call, the PREVIS_RESULT key, HIT or MISS, the reason the node recomputed, the sha256
of every output and the elapsed time.

The trace only reads the values execute hands it. It never mutates an input, an output or a cache entry, and the
switch is not part of the result cache key, so DEBUG LOG cannot change the frames, the other outputs or whether
the take is reused. Every failure inside it is swallowed, so the node computes and caches exactly what it
computes without it. SpatialDirectorRender overrides no fingerprint_inputs, the V3 spelling of IS_CHANGED, and
every record states that, so there is no per-node IS_CHANGED value to trace. ComfyUI decides its own execution
cache outside the node: a queue entry it answers from that cache never reaches execute and leaves no line, while
every call that does reach execute is logged, including the ones PREVIS_RESULT answers.

To remove the diagnostics for good, delete this module, the DEBUG LOG input in SpatialDirectorRender and the
four trace calls in its execute.
"""

import hashlib
import os
import threading
import time

import torch

from .projection import PERSPECTIVE_DEFAULT
from .spatial_masks import SpatialMaskPacket
from .jit_world_data import JitWorldPacket

LOG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache_debug.log")

OUTPUT_NAMES = ("PROMPT", "CAMERA_JSON", "SPATIAL_TEXT", "DIAGNOSTICS", "PREVIS_FRAMES", "COMPILER_INPUT",
                "DEBUG_DATA", "SPATIAL_FACTS_JSON", "RESOLVED_CINEMATIC_SCENE", "SPATIAL_MASKS", "JIT_WORLD_DATA")

HEADER = """\
SpatialDirector Render diagnostic trace
log file        {path}
written by      spatial_director/debug_log.py, switched on by the DEBUG LOG input of SpatialDirectorRender
cache under test spatial_director.previs_cache.ResultCache, one slot, keyed on the Render inputs
IS_CHANGED      each record states whether the node overrides fingerprint_inputs, the V3 spelling of
                IS_CHANGED. ComfyUI decides its own execution cache outside the node, so a queue entry it
                answers from that cache never reaches execute and is not logged; every call that does reach
                execute is.
layout          [call #n] wall clock, inputs, changed inputs, PREVIS_RESULT verdict, outputs, elapsed.
                A record without an outputs block means execute raised before finishing.
"""

_LOCK = threading.RLock()
_STATE = {"header": False, "calls": 0, "inputs": None, "keys": {}, "slot_key": None, "slot_call": None,
          "output_key": None, "output_lines": None}


def _emit(lines):
    try:
        with _LOCK:
            with open(LOG_PATH, "a", encoding="utf-8", newline="\n") as handle:
                if not _STATE["header"]:
                    handle.write(HEADER.format(path=LOG_PATH))
                    _STATE["header"] = True
                handle.write("\n".join(lines) + "\n")
    except OSError:
        pass


def _text_fingerprint(text):
    if not isinstance(text, str):
        text = repr(text)
    data = text.encode("utf-8", "surrogatepass")
    return hashlib.sha256(data).hexdigest(), f"chars={len(text)}"


def _duration_fingerprint(duration):
    try:
        value = repr(float(duration or 0.0))
    except (TypeError, ValueError):
        value = repr(duration)
    return hashlib.sha256(value.encode("utf-8", "backslashreplace")).hexdigest(), f"value={value}"


def _tensor_digest(tensor):
    raw = tensor.detach().to("cpu")
    if not raw.is_contiguous():
        raw = raw.contiguous()
    return hashlib.sha256(memoryview(raw.reshape(-1).view(torch.uint8).numpy())).hexdigest()


def _value_summary(value):
    if isinstance(value, JitWorldPacket):
        return repr(value)
    if isinstance(value, SpatialMaskPacket):
        return value.summary()
    if isinstance(value, torch.Tensor):
        return (f"sha256={_tensor_digest(value)} shape={list(value.shape)} dtype={value.dtype} "
                f"bytes={value.numel() * value.element_size()}")
    if isinstance(value, str):
        digest, label = _text_fingerprint(value)
        return f"sha256={digest} {label}"
    data = repr(value).encode("utf-8", "backslashreplace")
    return f"sha256={hashlib.sha256(data).hexdigest()} repr={len(data)}"


def _output_lines(output, note=""):
    lines = [f"  {'outputs'.ljust(16)}{note}".rstrip()]
    args = getattr(output, "args", ())
    for index, value in enumerate(args):
        name = OUTPUT_NAMES[index] if index < len(OUTPUT_NAMES) else f"output[{index}]"
        lines.append("    " + name.ljust(15) + " " + _value_summary(value))
    return lines


def _stamp():
    now = time.time()
    return f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(now))}.{int(now * 1000) % 1000:03d}"


class RenderTrace:
    """The record of one execute call; begin_render opens it and the node closes it."""

    __slots__ = ("index", "started", "key")

    def __init__(self):
        self.index = 0
        self.started = time.perf_counter()
        self.key = ""

    def opened(self, node_class, storyboard_result, scene_json, duration, report_object_occlusion=False, contrast_previs=False, perspective=PERSPECTIVE_DEFAULT, full_spatial_context=True, peripheral_vision=True, proxy_opacity=75, proxy_edge_width=4):
        fingerprints = (
            ("storyboard_result", _text_fingerprint(storyboard_result)),
            ("scene_json", _text_fingerprint(scene_json)),
            ("duration", _duration_fingerprint(duration)),
            ("report_object_occlusion", _text_fingerprint(repr(bool(report_object_occlusion)))),
            ("contrast_previs", _text_fingerprint(repr(bool(contrast_previs)))),
            ("perspective", _text_fingerprint(repr(perspective))),
            ("full_spatial_context", _text_fingerprint(repr(bool(full_spatial_context)))),
            ("peripheral_vision", _text_fingerprint(repr(bool(peripheral_vision)))),
            ("proxy_opacity", _text_fingerprint(repr(proxy_opacity))),
            ("proxy_edge_width", _text_fingerprint(repr(proxy_edge_width))),
        )
        if "fingerprint_inputs" in vars(node_class):
            changed_hook = "  IS_CHANGED      the node overrides fingerprint_inputs; its calls are not traced here"
        else:
            changed_hook = ("  IS_CHANGED      none; the node overrides no fingerprint_inputs, so there is no "
                            "per-node value to record")
        changed = []
        with _LOCK:
            _STATE["calls"] += 1
            self.index = _STATE["calls"]
            previous = _STATE["inputs"]
            lines = [f"[call #{self.index}] {_stamp()}  thread={threading.current_thread().name}  pid={os.getpid()}",
                     "  node            SpatialDirectorRender",
                     changed_hook]
            for name, (digest, size) in fingerprints:
                entry = f"    {name.ljust(17)} sha256={digest} {size}"
                before = previous.get(name) if previous else None
                if before is None:
                    entry += "   (no previous call)"
                elif before[0] == digest:
                    entry += "   unchanged"
                else:
                    entry += f"   CHANGED (was sha256={before[0]} {before[1]})"
                    changed.append(name)
                lines.append(entry)
            if previous is None:
                lines.append("  changed_inputs  none, this is the first logged call")
            elif changed:
                lines.append("  changed_inputs  " + ", ".join(changed))
            else:
                lines.append("  changed_inputs  none")
                lines.append(f"  reentry         execute ran again with the inputs identical to call "
                             f"#{self.index - 1}, so the re-schedule came from outside the node")
            _STATE["inputs"] = dict(fingerprints)
        _emit(lines)

    def cache_hit(self, key, output):
        self.key = key
        try:
            with _LOCK:
                known = _STATE["output_lines"] if _STATE["output_key"] == key else None
                stored_by = _STATE["slot_call"]
                _STATE["keys"].setdefault(key, self.index)
            lines = [f"  cache_key       {key}",
                     "  cache_check     HIT",
                     f"  recompute       none; PREVIS_RESULT returned the result stored by call #{stored_by}"]
            if known is None:
                known = _output_lines(output, f"the same NodeOutput as call #{stored_by}, so these are its hashes")
            lines.extend(known)
            lines.append(f"  elapsed         {time.perf_counter() - self.started:.3f} s")
            _emit(lines)
        except Exception:
            pass

    def cache_miss(self, key):
        self.key = key
        try:
            with _LOCK:
                slot_key = _STATE["slot_key"]
                stored_by = _STATE["slot_call"]
                first_seen = _STATE["keys"].setdefault(key, self.index)
                if len(_STATE["keys"]) > 32:
                    _STATE["keys"].pop(next(iter(_STATE["keys"])))
            if slot_key is None:
                reason = "the one-slot ResultCache is empty"
            elif slot_key == key:
                reason = "the one-slot ResultCache holds this key, but get() missed it"
            elif first_seen != self.index:
                reason = (f"the one-slot ResultCache holds key {slot_key} stored by call #{stored_by}; this key "
                          f"was rendered at call #{first_seen} and has been evicted since")
            else:
                reason = (f"the one-slot ResultCache holds key {slot_key} stored by call #{stored_by}; this key "
                          f"is new")
            _emit([f"  cache_key       {key}",
                   "  cache_check     MISS",
                   f"  recompute       {reason}"])
        except Exception:
            pass

    def computed(self, output):
        try:
            lines = _output_lines(output)
            elapsed = f"  elapsed         {time.perf_counter() - self.started:.3f} s"
            with _LOCK:
                _STATE["output_key"] = self.key
                _STATE["output_lines"] = lines
                _STATE["slot_key"] = self.key
                _STATE["slot_call"] = self.index
            _emit(lines + [elapsed])
        except Exception:
            pass


class _NoTrace:
    """What execute gets while DEBUG LOG is off: no hashing, no reads, no writes."""

    __slots__ = ()

    def cache_hit(self, key, output):
        pass

    def cache_miss(self, key):
        pass

    def computed(self, output):
        pass


_OFF = _NoTrace()


def begin_render(enabled, node_class, storyboard_result, scene_json, duration, report_object_occlusion=False, contrast_previs=False, perspective=PERSPECTIVE_DEFAULT, full_spatial_context=True, peripheral_vision=True, proxy_opacity=75, proxy_edge_width=4):
    """Open a trace for one execute call; with DEBUG LOG off the trace does nothing at all."""
    if not enabled:
        return _OFF
    trace = RenderTrace()
    try:
        trace.opened(node_class, storyboard_result, scene_json, duration, report_object_occlusion, contrast_previs, perspective, full_spatial_context, peripheral_vision, proxy_opacity, proxy_edge_width)
    except Exception:
        pass
    return trace
