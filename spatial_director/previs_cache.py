"""One-slot memo for the SpatialDirector Render result.

The node is deterministic in the three inputs it receives, but ComfyUI's execution cache also keys on the
ancestry: an LLM node that reports a change on every queue invalidates the render even when it returns the
same text. This keeps the last result in process so an unchanged prompt, scene and duration return the
previous frames instead of rendering the take again. One entry only: a new input set replaces it.
"""

import hashlib
import threading

VERSION = 20


class ResultCache:
    __slots__ = ("_lock", "_key", "_result")

    def __init__(self):
        self._lock = threading.Lock()
        self._key = None
        self._result = None

    @staticmethod
    def key(storyboard_result, scene_json, duration, report_object_occlusion=False, contrast_previs=False, full_spatial_context=True, peripheral_vision=True, strict_visibility=None, perspective=0.0, peripheral_horizontal=20, peripheral_vertical=21, peripheral_left=None, peripheral_right=None, proxy_opacity=75, proxy_edge_width=4, ascii_spatial_map=False, cinematic_motion=False, motion_strength=0, wide_dolly_zoom=False, wide_dolly_amount=100):
        digest = hashlib.sha256(b"spatialdirector-previs-v%d\0" % VERSION)
        from .raster_backend import backend_key, active_backend
        from .ray_engine import ray_mode
        digest.update(repr(backend_key()).encode('ascii'))
        digest.update(b"\0ray_engine=")
        digest.update(ray_mode(active_backend()).encode('ascii'))
        # Preserve ordinary keys while disambiguating embedded NUL separators.
        if "\0" in (storyboard_result or "") or "\0" in (scene_json or ""):
            digest.update(b"length-prefixed-text\0")
            for text in (storyboard_result, scene_json):
                value = (text or "").encode("utf-8", "surrogatepass")
                digest.update(len(value).to_bytes(8, "big"))
                digest.update(value)
        for text in (storyboard_result, scene_json):
            digest.update((text or "").encode("utf-8", "surrogatepass"))
            digest.update(b"\0")
        digest.update(repr(float(duration or 0.0)).encode("ascii"))
        digest.update(b"\0perspective=")
        digest.update(repr(float(perspective or 0.0)).encode("ascii"))
        digest.update(b"\0object_occlusion=")
        digest.update(b"1" if report_object_occlusion else b"0")
        digest.update(b"\0contrast_previs=")
        digest.update(b"1" if contrast_previs else b"0")
        digest.update(b"\0proxy_style=")
        digest.update(repr((int(proxy_opacity), int(proxy_edge_width))).encode("ascii"))
        digest.update(b"\0full_spatial_context=")
        digest.update(b"1" if full_spatial_context else b"0")
        digest.update(b"\0peripheral_vision=")
        digest.update(b"1" if (peripheral_vision if strict_visibility is None else strict_visibility) else b"0")
        if peripheral_vision:
            digest.update(b"\0peripheral_angles=")
            digest.update(repr((float(peripheral_horizontal), float(peripheral_vertical), peripheral_left, peripheral_right)).encode("ascii"))
        # Appended only when the symbolic map is ON, so an ASCII-OFF key stays byte-identical
        # to the key produced before the option existed.
        if ascii_spatial_map:
            digest.update(b"\0ascii_spatial_map=1")
        if cinematic_motion and motion_strength > 0:
            digest.update(
                b"\0cinematic_motion_v2="
                + str(int(motion_strength)).encode("ascii")
            )
        if wide_dolly_zoom:
            digest.update(b"\0wide_dolly_v1=" + repr(float(wide_dolly_amount)).encode("ascii"))
        return digest.hexdigest()

    def get(self, key):
        with self._lock:
            return self._result if self._key == key else None

    def put(self, key, result):
        with self._lock:
            self._key = key
            self._result = result

    def discard(self, key):
        with self._lock:
            if self._key == key:
                self._key = None
                self._result = None
