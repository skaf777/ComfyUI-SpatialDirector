"""Persistent response cache for SpatialDirector Vision Director V2.

This module is deliberately independent of ComfyUI's graph cache. It stores only a completed,
structurally valid director answer keyed by the exact request inputs of one V2 execution, and
reuses that answer after a ComfyUI restart, cache eviction or queue replay without another HTTP
request.

It is not a second director, a second Resolver or a second transport. It never rewrites the
answer, it never measures a scene and it never stores request payloads, images, manifests,
cards, JPEG data URLs, diagnostics, request JSON or API keys. The cache directory is::

    <ComfyUI user directory>/spatialdirector/vision_director_v2_cache/v1/<sha256>.json

For tests and portable runs the directory can be redirected with
``SPATIALDIRECTOR_VISION_DIRECTOR_CACHE_ROOT``, which names the v1 cache directory directly.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .. import camera
from . import contracts, resolver
from . import library as store
from . import vision_analysis, vision_client, vision_director

REQUEST_CACHE_SCHEMA = "spatialdirector.vision_director_v2.request/1"
CACHE_FOLDER = ("spatialdirector", "vision_director_v2_cache", "v1")
CACHE_ROOT_ENV = "SPATIALDIRECTOR_VISION_DIRECTOR_CACHE_ROOT"
STATUS_PREFIX = "[SpatialDirector Vision Director V2] "

MAX_ENTRY_BYTES = 8 * 1024 * 1024
MAX_CACHE_BYTES = 128 * 1024 * 1024
MAX_CACHE_ENTRIES = 256
TEMP_STALE_SECONDS = 3600

_KEY_RE = re.compile(r"^[0-9a-f]{64}$")
_KEY_FILE_RE = re.compile(r"^[0-9a-f]{64}\.json$")
_TEMP_RE = re.compile(r"^\.vd-.*\.tmp$")

_ENTRY_KEYS = {"schema", "key", "payload", "payload_sha256"}
_PAYLOAD_KEYS = {"storyboard_result", "raw_response", "usage", "finish_reason"}
_USAGE_KEYS = {"references", "cinematic_keyframes", "request_bytes", "request_limit_bytes",
               "image_analysis_size"}

# Per-key locks keep concurrent executions of the same key single-flight without a global
# network lock. The registry only holds keys with active waiters and is therefore bounded by
# concurrency, not by the number of cached entries.
class _KeyLockEntry:
    __slots__ = ("lock", "users")

    def __init__(self):
        self.lock = threading.Lock()
        self.users = 0


_KEY_LOCKS: dict[str, _KeyLockEntry] = {}
_KEY_LOCKS_GUARD = threading.Lock()
_DIRECTORY_LOCK = threading.Lock()


def sha256_text(text: str) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


def canonical_bytes(document) -> bytes:
    return json.dumps(
        document,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def status_line(status: str, *, key: str = "", detail: str = "", reason: str = "") -> str:
    short = f"{key[:8]}..." if key else ""
    if status == "HIT":
        return STATUS_PREFIX + f"CACHE HIT  key={short} | API requests: none"
    if status == "MISS":
        line = STATUS_PREFIX + f"CACHE MISS key={short} | generating storyboard"
        if detail:
            line += f" | {detail}"
        return line
    if status == "STORED":
        return STATUS_PREFIX + f"CACHE STORED key={short}"
    if status == "BYPASS":
        return STATUS_PREFIX + f"CACHE BYPASS | {reason or 'hash unavailable'}"
    if status == "NOT STORED":
        return STATUS_PREFIX + f"CACHE NOT STORED | {reason or 'not eligible'}"
    return STATUS_PREFIX + f"CACHE {status}"


# --- key -------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class CacheKey:
    key: str | None
    reason: str = ""
    gallery_on: bool = False
    gallery: dict | None = None
    options: dict = field(default_factory=dict)


def strict_tensor_signature(tensor) -> dict:
    """Shape, dtype and SHA256 of every raw byte; no reference to the tensor is kept."""
    try:
        import torch  # noqa: PLC0415 - lazy so pure utilities import without torch
        is_torch = isinstance(tensor, torch.Tensor)
    except Exception:
        torch = None
        is_torch = False
    if is_torch:
        cpu = tensor.detach().cpu().contiguous()
        raw = cpu.reshape(-1).view(torch.uint8).numpy()
        digest = hashlib.sha256(memoryview(raw)).hexdigest()
        return {"shape": [int(value) for value in cpu.shape],
                "dtype": str(cpu.dtype), "sha256": digest}
    import numpy as np  # noqa: PLC0415 - available with ComfyUI

    array = np.ascontiguousarray(tensor)
    digest = hashlib.sha256(array.tobytes()).hexdigest()
    return {"shape": [int(value) for value in array.shape],
            "dtype": str(array.dtype), "sha256": digest}


def normalized_request_options(*, provider="DeepSeek", base_url="", model="", api_key="",
                               temperature=0.7, top_p=0.95, top_k=0, max_tokens=8192,
                               seed=0, thinking="AUTO", timeout=180,
                               image_analysis_size="1024 px", image_quality=90,
                               max_request_mb=0.0) -> dict:
    """The request options exactly as ``vision_director.direct`` and ``vision_client`` use them.

    The API key is represented only by a SHA256 of its effective (stripped) value. Floats are
    not rounded. ``timeout`` is included conservatively: it is a node configuration input.
    """
    provider_text = str(provider or "").strip()
    base_text = (str(base_url or "").strip()
                 or vision_client.DEFAULT_BASE_URLS.get(provider_text, "")).rstrip("/")
    try:
        max_mb = float(max_request_mb or 0)
    except (TypeError, ValueError):
        max_mb = 0.0
    quality = int(image_quality or vision_client.DEFAULT_QUALITY)
    return {
        "provider": provider_text,
        "base_url": base_text,
        "model": str(model or "").strip(),
        "api_key_scope": sha256_text(str(api_key or "").strip()),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "top_k": int(top_k or 0),
        "max_tokens": int(max_tokens),
        "seed": int(seed),
        "thinking": str(thinking or "AUTO").strip().upper(),
        "timeout": max(1, int(timeout or 1)),
        "image_analysis_size": str(image_analysis_size),
        "image_quality": quality,
        "max_request_mb": max_mb,
    }


def verified_active_gallery(library_id: str, active_cards) -> tuple[dict | None, str]:
    """Verify every active original through the store and build its ordered identity."""
    name = str(library_id or "").strip()
    if not name:
        return None, "the gallery manifest has no library_id"
    cards = []
    for card in active_cards or ():
        if not isinstance(card, dict):
            return None, "an active card is not a JSON object"
        code = str(card.get("code") or card.get("card_id") or "?")
        try:
            ok, reason = store.verify_card_file(name, card)
        except Exception as error:  # noqa: BLE001 - verification failure must not crash the node
            return None, f"{code}: {type(error).__name__}"
        if not ok:
            return None, f"{code}: {reason}"
        try:
            path = store.image_path(name, card)
            actual = store.sha256_bytes(path.read_bytes())
        except Exception as error:  # noqa: BLE001
            return None, f"{code}: {type(error).__name__}"
        recorded = str(card.get("sha256") or "")
        if recorded and actual != recorded:
            return None, f"{code}: the image no longer matches its recorded sha256"
        cards.append({
            "card_id": str(card.get("card_id") or ""),
            "code": str(card.get("code") or ""),
            "sha256": actual,
        })
    return {"library_id": name, "cards": cards}, ""


def make_request_key(*, system_prompt, keyframe_skill, storyboard_input, scene_json,
                     reference_images=(), gallery_effective=False, library_id="",
                     active_cards=(), provider="DeepSeek", base_url="", model="",
                     api_key="", temperature=0.7, top_p=0.95, top_k=0, max_tokens=8192,
                     seed=0, thinking="AUTO", timeout=180, image_analysis_size="1024 px",
                     image_quality=90, max_request_mb=0.0) -> CacheKey:
    """The exact content key of one V2 execution, or BYPASS with a safe reason."""
    try:
        gallery_on = bool(gallery_effective)
        gallery_descriptor = None
        if gallery_on:
            gallery_descriptor, verify_error = verified_active_gallery(library_id, active_cards)
            if verify_error:
                return CacheKey(None, f"gallery verification failed: {verify_error}")
        options = normalized_request_options(
            provider=provider, base_url=base_url, model=model, api_key=api_key,
            temperature=temperature, top_p=top_p, top_k=top_k, max_tokens=max_tokens,
            seed=seed, thinking=thinking, timeout=timeout,
            image_analysis_size=image_analysis_size, image_quality=image_quality,
            max_request_mb=max_request_mb)
        pictures = [strict_tensor_signature(image)
                    for image in (reference_images or ()) if image is not None]
        content = {
            "schema": REQUEST_CACHE_SCHEMA,
            "system": sha256_text(str(system_prompt or "").strip()),
            "storyboard": sha256_text(
                storyboard_input if isinstance(storyboard_input, str)
                else str(storyboard_input or "")),
            "scene": sha256_text(str(scene_json or "").strip()),
            "keyframe_skill": (sha256_text(str(keyframe_skill or "").strip())
                               if gallery_on else None),
            "pictures": pictures,
            "gallery": gallery_descriptor if gallery_on else None,
            "request_options": options,
        }
        key = hashlib.sha256(canonical_bytes(content)).hexdigest()
        return CacheKey(key, "", gallery_on=gallery_on, gallery=gallery_descriptor,
                        options=options)
    except Exception as error:  # noqa: BLE001 - any hashing failure is a documented BYPASS
        return CacheKey(None, f"hash unavailable ({type(error).__name__})")


# --- storage ---------------------------------------------------------------------------------------------------------

def _default_cache_dir() -> Path:
    override = os.environ.get(CACHE_ROOT_ENV)
    if override:
        return Path(override)
    import folder_paths  # noqa: PLC0415 - imported lazily so pure utilities need no ComfyUI

    return Path(folder_paths.get_user_directory()).joinpath(*CACHE_FOLDER)


def _nonnegative_int(value, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        converted = int(value)
    except (TypeError, ValueError):
        return default
    return converted if converted >= 0 else default


def safe_usage(usage) -> dict:
    source = usage if isinstance(usage, dict) else {}
    return {
        "references": _nonnegative_int(source.get("references")),
        "cinematic_keyframes": _nonnegative_int(source.get("cinematic_keyframes")),
        "request_bytes": _nonnegative_int(source.get("request_bytes")),
        "request_limit_bytes": _nonnegative_int(source.get("request_limit_bytes")),
        "image_analysis_size": str(source.get("image_analysis_size") or ""),
    }


def _validate_payload(payload) -> tuple[bool, str]:
    if not isinstance(payload, dict):
        return False, "invalid payload: not an object"
    if set(payload) != _PAYLOAD_KEYS:
        return False, "invalid payload: unexpected fields"
    for name in ("storyboard_result", "raw_response"):
        value = payload.get(name)
        if not isinstance(value, str) or not value.strip():
            return False, f"invalid payload: {name} is empty"
    usage = payload.get("usage")
    if not isinstance(usage, dict) or set(usage) != _USAGE_KEYS:
        return False, "invalid payload: bad usage"
    for name in ("references", "cinematic_keyframes", "request_bytes", "request_limit_bytes"):
        value = usage.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return False, f"invalid payload: bad usage.{name}"
    size = usage.get("image_analysis_size")
    if not isinstance(size, str) or size not in vision_client.SIZE_MODES:
        return False, "invalid payload: bad usage.image_analysis_size"
    finish = payload.get("finish_reason")
    if finish is not None and finish != "stop":
        return False, "invalid payload: bad finish_reason"
    return True, ""


def payload_from_result(result) -> dict:
    return {
        "storyboard_result": str(result.storyboard_result),
        "raw_response": str(result.raw_response),
        "usage": safe_usage(getattr(result, "usage", None)),
        "finish_reason": (None if getattr(result, "finish_reason", None) in (None, "")
                          else str(result.finish_reason)),
    }


def make_entry(key: str, payload: dict) -> dict:
    return {
        "schema": REQUEST_CACHE_SCHEMA,
        "key": key,
        "payload": payload,
        "payload_sha256": hashlib.sha256(canonical_bytes(payload)).hexdigest(),
    }


def _validate_entry(entry, key: str) -> tuple[bool, str]:
    if not isinstance(entry, dict):
        return False, "corrupt entry: not an object"
    if set(entry) != _ENTRY_KEYS:
        return False, "corrupt entry: unexpected fields"
    if entry.get("schema") != REQUEST_CACHE_SCHEMA:
        return False, "schema mismatch"
    if entry.get("key") != key:
        return False, "key mismatch"
    payload = entry.get("payload")
    ok, reason = _validate_payload(payload)
    if not ok:
        return False, reason
    recorded = entry.get("payload_sha256")
    if not isinstance(recorded, str) or not _KEY_RE.match(recorded):
        return False, "checksum mismatch"
    digest = hashlib.sha256(canonical_bytes(payload)).hexdigest()
    if digest != recorded:
        return False, "checksum mismatch"
    return True, ""


def atomic_write_json(path: Path, entry: dict) -> None:
    data = canonical_bytes(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".vd-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        # On Windows a concurrent reader can briefly hold the destination without
        # delete sharing. Retry only the atomic rename, keeping the previous JSON intact.
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                break
            except PermissionError as error:
                if getattr(error, 'winerror', None) not in (5, 32, 33) or attempt == 4:
                    raise
                time.sleep(0.02 * 2 ** attempt)
    finally:
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            pass


def _enforce_limits(directory: Path, keep_path: Path) -> None:
    with _DIRECTORY_LOCK:
        try:
            listing = list(directory.iterdir())
        except OSError:
            return
        now = time.time()
        files = []
        total = 0
        for path in listing:
            try:
                if not path.is_file():
                    continue
            except OSError:
                continue
            name = path.name
            if _TEMP_RE.match(name):
                try:
                    if now - path.stat().st_mtime > TEMP_STALE_SECONDS:
                        path.unlink()
                except OSError:
                    pass
                continue
            if not _KEY_FILE_RE.match(name):
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            files.append((path, int(stat.st_size), int(stat.st_mtime_ns)))
            total += int(stat.st_size)
        count = len(files)
        if count <= MAX_CACHE_ENTRIES and total <= MAX_CACHE_BYTES:
            return
        files.sort(key=lambda item: (item[2], item[0].name))
        for path, size, _mtime in files:
            if count <= MAX_CACHE_ENTRIES and total <= MAX_CACHE_BYTES:
                break
            if path == keep_path:
                continue
            try:
                path.unlink()
            except OSError:
                continue
            count -= 1
            total -= size


def _key_lock(key: str):
    @contextlib.contextmanager
    def holder():
        with _KEY_LOCKS_GUARD:
            entry = _KEY_LOCKS.get(key)
            if entry is None:
                entry = _KeyLockEntry()
                _KEY_LOCKS[key] = entry
            entry.users += 1
        try:
            with entry.lock:
                yield
        finally:
            with _KEY_LOCKS_GUARD:
                entry.users -= 1
                if entry.users <= 0:
                    _KEY_LOCKS.pop(key, None)

    return holder()


class DirectorCache:
    """Disk-only persistent cache of completed Vision Director V2 answers."""

    def __init__(self, root=None):
        self._root = Path(root) if root is not None else None

    def cache_dir(self) -> Path:
        return self._root if self._root is not None else _default_cache_dir()

    def path_for(self, key: str) -> Path:
        return self.cache_dir() / f"{key}.json"

    def availability(self) -> tuple[bool, str]:
        try:
            self.cache_dir()
        except Exception as error:  # noqa: BLE001
            return False, f"cache storage unavailable ({type(error).__name__})"
        return True, ""

    def single_flight(self, key: str | None):
        if not key:
            return contextlib.nullcontext()
        return _key_lock(key)

    def read_result(self, key: str) -> tuple[dict | None, str]:
        if not isinstance(key, str) or not _KEY_RE.match(key):
            return None, "invalid key"
        try:
            directory = self.cache_dir()
        except Exception as error:  # noqa: BLE001
            return None, f"storage unavailable ({type(error).__name__})"
        path = directory / f"{key}.json"
        try:
            if not path.exists():
                return None, "missing"
            if not path.is_file():
                return None, "corrupt entry: not a file"
            if path.stat().st_size > MAX_ENTRY_BYTES:
                return None, "entry exceeds size limit"
            raw = path.read_bytes()
        except FileNotFoundError:
            return None, "missing"
        except OSError as error:
            message = getattr(error, "strerror", None) or type(error).__name__
            return None, f"read failed ({message})"
        try:
            entry = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None, "corrupt entry: invalid JSON"
        try:
            ok, reason = _validate_entry(entry, key)
        except Exception:  # noqa: BLE001
            ok, reason = False, "corrupt entry: unreadable"
        if not ok:
            return None, reason
        try:
            os.utime(path, None)
        except OSError:
            pass
        return entry["payload"], ""

    def read(self, key: str) -> dict | None:
        payload, _reason = self.read_result(key)
        return payload

    def write(self, key: str, payload: dict) -> tuple[bool, str]:
        if not isinstance(key, str) or not _KEY_RE.match(key):
            return False, "invalid key"
        try:
            ok, reason = _validate_payload(payload)
        except Exception as error:  # noqa: BLE001
            return False, f"invalid payload ({type(error).__name__})"
        if not ok:
            return False, reason
        try:
            entry = make_entry(key, payload)
            data_size = len(canonical_bytes(entry))
        except Exception as error:  # noqa: BLE001
            return False, f"serialization failed ({type(error).__name__})"
        if data_size > MAX_ENTRY_BYTES:
            return False, "entry exceeds 8 MiB limit"
        try:
            directory = self.cache_dir()
            path = directory / f"{key}.json"
            atomic_write_json(path, entry)
        except OSError as error:
            message = getattr(error, "strerror", None) or type(error).__name__
            return False, f"write failed ({message})"
        except Exception as error:  # noqa: BLE001
            return False, f"write failed ({type(error).__name__})"
        try:
            _enforce_limits(directory, path)
        except Exception:  # noqa: BLE001 - limits never undo a completed write
            pass
        return True, ""


def get_v2_director_cache() -> DirectorCache:
    return DirectorCache()


# --- storage eligibility ---------------------------------------------------------------------------------------------

def storage_eligibility(*, director_result, resolved_status: str = "",
                        content_changed: bool = False, api_key: str = "") -> tuple[bool, str]:
    """Whether a finished run may be preserved as a completed answer, and why not."""
    storyboard_result = str(getattr(director_result, "storyboard_result", "") or "")
    raw_response = str(getattr(director_result, "raw_response", "") or "")
    if not storyboard_result.strip():
        return False, "empty storyboard result"
    if not raw_response.strip():
        return False, "empty raw response"
    finish = getattr(director_result, "finish_reason", None)
    if finish is not None and finish != "stop":
        return False, f"finish_reason={finish}"
    secret = str(api_key or "").strip()
    if secret and (secret in storyboard_result or secret in raw_response):
        return False, "an authentication value appears in the answer"
    if content_changed:
        return False, "active gallery changed during the request"
    if str(resolved_status or "") == "ERROR":
        return False, "resolver reported a damaged service block"

    binding_block = contracts.find_block(raw_response)
    if binding_block.found:
        if binding_block.error:
            return False, "incomplete [KEYFRAME BINDINGS] block"
        _document, error = contracts.parse_block_json(binding_block.json_text)
        if error:
            return False, "invalid [KEYFRAME BINDINGS] block"
    analysis_block = vision_analysis.find_analysis_block(raw_response)
    if analysis_block.found:
        if analysis_block.error:
            return False, "incomplete [KEYFRAME ANALYSIS] block"
        _document, error = vision_analysis.parse_analysis_block(analysis_block.json_text)
        if error:
            return False, "invalid [KEYFRAME ANALYSIS] block"

    _prompt, camera_text = camera.split_camera(storyboard_result)
    if not camera_text.strip():
        return False, "missing or unreadable [CAMERA JSON]"
    try:
        document = json.loads(camera_text)
    except (TypeError, json.JSONDecodeError):
        return False, "missing or unreadable [CAMERA JSON]"
    if not isinstance(document, dict) or not isinstance(document.get("shots"), list):
        return False, "missing or unreadable [CAMERA JSON]"
    if not resolver.camera_shot_ids(storyboard_result):
        return False, "missing or unreadable [CAMERA JSON]"
    return True, ""


# --- hit restoration -------------------------------------------------------------------------------------------------

def restore_cached_director_result(payload: dict, *, key: str,
                                   options: dict | None = None, api_key: str = ""):
    """Rebuild the pre-Resolver DirectorResult from a validated stored payload."""
    options = options if isinstance(options, dict) else {}
    original = safe_usage(payload.get("usage"))
    historical = dict(original)
    usage = {
        "references": 0,
        "cinematic_keyframes": 0,
        "request_bytes": 0,
        "request_limit_bytes": original["request_limit_bytes"],
        "image_analysis_size": original["image_analysis_size"],
        "persisted_analysis": 0,
        "historical_usage": historical,
    }
    provider = vision_client.redact(str(options.get("provider") or ""), api_key)
    base_url = vision_client.redact(str(options.get("base_url") or ""), api_key)
    model = vision_client.redact(str(options.get("model") or ""), api_key)
    lines = [
        vision_director.DIRECTOR_HEADER,
        "",
        "Status: COMPLETE (CACHE HIT - completed answer reused; no API request was made in this run)",
        f"Provider: {provider}",
        f"Base URL: {base_url}",
        f"Model: {model or '(not set)'}",
        f"Cache key: {key}",
        "Original request (historical): "
        f"{original['references']} reference images, "
        f"{original['cinematic_keyframes']} cinematic keyframes, "
        f"{original['request_bytes']} bytes of {original['request_limit_bytes']} bytes, "
        f"image analysis size {original['image_analysis_size']}",
        "Analysis entries persisted: 0",
        "API key: not logged",
    ]
    return vision_director.DirectorResult(
        storyboard_result=payload["storyboard_result"],
        shot_library_json="",
        diagnostics="\n".join(lines),
        raw_response=payload["raw_response"],
        notes=["CACHE HIT: the completed answer was reused; no API request was made in this run"],
        snapshot={},
        usage=usage,
        finish_reason=payload.get("finish_reason"),
    )
