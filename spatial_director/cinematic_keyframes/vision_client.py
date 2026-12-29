"""A small OpenAI-compatible multimodal transport.

Only the two public routes are used: ``GET {base_url}/models`` and
``POST {base_url}/chat/completions``. The module sends standard JSON over ``urllib`` and keeps
the provider-specific extras away from servers that reject them: they are added only for the
selected provider, and a strict backend that answers 400/422/500 gets one retry without them.

No model is installed, started or unloaded here. The API key is never written to a diagnostic,
a manifest or the console.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field

PROVIDERS = ("DeepSeek", "OpenAI Compatible / Local")
DEFAULT_BASE_URLS = {
    "DeepSeek": "https://api.deepseek.com/v1",
    "OpenAI Compatible / Local": "http://localhost:1234/v1",
}

SIZE_MODES = {"512 px": 512, "768 px": 768, "1024 px": 1024, "Original": None}
DEFAULT_SIZE_MODE = "1024 px"
DEFAULT_QUALITY = 90
DEEPSEEK_EFFORTS = ("LOW", "HIGH", "MAX")

# Bytes a provider is assumed to accept when the user leaves MAX REQUEST MB at 0. They are
# only defaults for the pre-flight estimate; the node never rejects an image because another
# provider has a tighter limit.
DEFAULT_REQUEST_LIMIT_MB = {"DeepSeek": 32.0, "OpenAI Compatible / Local": 64.0}

# Fields outside the OpenAI chat schema; a strict server rejects the whole body when it sees one.
EXTENSION_FIELDS = ("top_k", "seed", "thinking", "chat_template_kwargs")


class VisionClientError(RuntimeError):
    """The model server cannot answer this request."""

    def __init__(self, message: str, *, status: int = 0):
        super().__init__(message)
        self.status = int(status or 0)


def endpoint(base_url: str, path: str) -> str:
    base = str(base_url or "").strip().rstrip("/")
    if not base:
        raise VisionClientError("BASE URL is empty; enter the OpenAI-compatible server address")
    if not base.lower().startswith(("http://", "https://")):
        raise VisionClientError(f"BASE URL {base!r} is not an http:// or https:// address")
    return base + path


def server_root(base_url: str) -> str:
    base = str(base_url or "").strip().rstrip("/")
    if base.lower().endswith("/v1"):
        return base[:-3].rstrip("/")
    return base


def redact(text, api_key: str = "") -> str:
    """A message safe for diagnostics and logs."""
    value = str(text or "")
    key = str(api_key or "").strip()
    if key:
        value = value.replace(key, "[redacted api key]")
    return value


# --- HTTP ------------------------------------------------------------------------------------------------------------

def _request_json(url: str, *, method: str = "GET", payload=None, api_key: str = "",
                  timeout: int = 60):
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    key = str(api_key or "").strip()
    if key:
        headers["Authorization"] = "Bearer " + key
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=max(1, int(timeout or 1))) as response:
            body = response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as error:
        try:
            body = error.read().decode("utf-8", "replace")
        except Exception:
            body = ""
        raise VisionClientError(_http_message(error.code, body, url, api_key),
                                status=int(error.code or 0)) from error
    except urllib.error.URLError as error:
        reason = redact(getattr(error, "reason", error), api_key)
        raise VisionClientError(f"cannot reach {url}: {reason}") from error
    except TimeoutError as error:
        raise VisionClientError(f"{url} did not answer within {timeout} s") from error
    try:
        return json.loads(body)
    except json.JSONDecodeError as error:
        raise VisionClientError(
            f"{url} answered with something that is not JSON: "
            f"{redact(body[:300], api_key)!r}") from error


def _http_message(status: int, body: str, url: str, api_key: str) -> str:
    text = redact(str(body or "").strip(), api_key)
    if len(text) > 1200:
        text = text[:1200] + "…"
    hints = {
        400: "the request was refused (check the model, the parameters and whether it accepts images)",
        401: "authorization failed (check API KEY)",
        403: "authorization failed (the key is not allowed to use this model)",
        404: "the endpoint or the model was not found (check BASE URL and MODEL)",
        413: "the request is too large for this server (lower IMAGE ANALYSIS SIZE or the images)",
        429: "the server is rate limited; try again later",
        500: "the server failed while handling the request",
        503: "the model is not available on this server",
    }
    hint = hints.get(int(status), "the server returned an error")
    low = text.lower()
    if int(status) in (400, 413) and "context" in low and ("length" in low or "token" in low):
        hint = ("the request exceeds the model context window; lower IMAGE ANALYSIS SIZE, "
                "MAX TOKENS or the number of images")
    elif int(status) == 400 and any(word in low for word in ("image", "vision", "multimodal",
                                                             "image_url")):
        hint = ("the model or server appears not to accept image input; choose a multimodal "
                "model")
    return f"HTTP {status} from {url}: {hint}. {text}".strip()


def list_models(base_url: str, api_key: str = "", timeout: int = 15, *,
                provider: str = "") -> list:
    """Model ids served at ``base_url``.

    The OpenAI ``/models`` route is tried first. An OpenAI-compatible local server that keeps a
    richer catalogue (LM Studio) is asked for its native list when the first answer is empty.
    """
    url = endpoint(base_url, "/models")
    items, first_error = [], None
    try:
        items = _model_items(_request_json(url, api_key=api_key, timeout=timeout))
    except VisionClientError as error:
        first_error = error
    if not items and provider == "OpenAI Compatible / Local":
        try:
            native = server_root(base_url) + "/api/v1/models"
            items = _model_items(_request_json(native, api_key=api_key, timeout=timeout),
                                 native=True)
        except VisionClientError:
            pass
    if not items and first_error is not None:
        raise first_error
    return items


def _model_items(payload, *, native: bool = False) -> list:
    if isinstance(payload, dict):
        items = payload.get("data")
        if items is None:
            items = payload.get("models")
    else:
        items = payload
    models = []
    for item in items or ():
        if isinstance(item, str):
            model_id = item.strip()
        elif isinstance(item, dict):
            model_id = str(item.get("id") or item.get("name") or item.get("key") or "").strip()
        else:
            model_id = ""
        if model_id and model_id not in models:
            models.append(model_id)
    return models


# --- request ---------------------------------------------------------------------------------------------------------

def provider_parameters(provider: str, *, thinking: str = "AUTO", seed: int = 0,
                        top_k: int = 0) -> dict:
    """Extras that only the named provider dialect receives."""
    extras = {}
    if provider == "OpenAI Compatible / Local":
        if int(top_k or 0) > 0:
            extras["top_k"] = int(top_k)
        if int(seed or 0) >= 0:
            extras["seed"] = int(seed)
        mode = str(thinking or "AUTO").strip().upper()
        if mode in ("ON", "OFF"):
            # Qwen/GLM-style chat templates read one of these two names; the other is ignored.
            extras["chat_template_kwargs"] = {"enable_thinking": mode == "ON",
                                              "thinking": mode == "ON"}
    elif provider == "DeepSeek":
        mode = str(thinking or "AUTO").strip().upper()
        if mode in DEEPSEEK_EFFORTS:
            extras["thinking"] = {"type": "enabled"}
            extras["reasoning_effort"] = mode.lower()
        elif mode in ("ON", "OFF"):
            extras["thinking"] = {"type": "enabled" if mode == "ON" else "disabled"}
    return extras


def build_payload(model: str, messages, *, temperature: float = 0.7, top_p: float = 0.95,
                  max_tokens: int = 8192, provider: str = "DeepSeek", thinking: str = "AUTO",
                  seed: int = 0, top_k: int = 0) -> tuple[dict, dict]:
    payload = {
        "model": str(model or "").strip(),
        "messages": messages,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_tokens": int(max_tokens),
        "stream": False,
    }
    extras = provider_parameters(provider, thinking=thinking, seed=seed, top_k=top_k)
    payload.update(extras)
    return payload, extras


def post_chat(base_url: str, payload: dict, api_key: str = "", timeout: int = 180, *, on_request=None) -> tuple:
    """POST one chat request. Returns ``(response, notes)``; one retry without extras."""
    url = endpoint(base_url, "/chat/completions")
    try:
        if on_request:
            on_request()
        return _checked_chat(_request_json(url, method="POST", payload=payload, api_key=api_key,
                                            timeout=timeout), api_key)
    except VisionClientError as error:
        extras = [name for name in EXTENSION_FIELDS if name in payload]
        explicit_effort = "reasoning_effort" in payload or payload.get("thinking") == {"type": "disabled"}
        if explicit_effort or not extras or error.status not in (400, 422, 500):
            raise
        stripped = {name: value for name, value in payload.items() if name not in EXTENSION_FIELDS}
        note = f"{url} refused {', '.join(extras)} (HTTP {error.status}); retried without them"
        try:
            if on_request:
                on_request()
            response, notes = _checked_chat(
                _request_json(url, method="POST", payload=stripped, api_key=api_key,
                              timeout=timeout), api_key)
        except VisionClientError as retry_error:
            raise VisionClientError(f"{error}\n{note}\n[retry] {retry_error}",
                                    status=retry_error.status) from retry_error
        return response, [note] + notes


def _checked_chat(payload, api_key: str) -> tuple:
    if not isinstance(payload, dict):
        raise VisionClientError("the chat endpoint returned a non-object response")
    if "choices" not in payload:
        error = payload.get("error")
        if error:
            if isinstance(error, dict):
                error = error.get("message") or json.dumps(error, ensure_ascii=False)
            raise VisionClientError(
                f"the server answered 200 with an error instead of a completion: "
                f"{redact(error, api_key)}")
        raise VisionClientError("the chat endpoint returned no choices")
    return payload, []


def completion_text(response: dict) -> tuple[str, list]:
    """The assistant text, plus notes about an unusual finish reason."""
    try:
        choice = (response.get("choices") or [])[0]
        message = choice.get("message") or {}
        content = message.get("content")
    except (AttributeError, IndexError, TypeError):
        raise VisionClientError("the chat response has no message content")
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                parts.append(str(part.get("text") or ""))
        content = "".join(parts)
    if not isinstance(content, str):
        content = "" if content is None else str(content)
    notes = []
    finish = str(choice.get("finish_reason") or "")
    if finish == "length":
        notes.append("the answer was cut off by MAX TOKENS (finish_reason=length)")
    if not content.strip():
        raise VisionClientError("the model returned an empty answer")
    return content, notes


def completion_finish_reason(response: dict) -> str | None:
    """The ``finish_reason`` of the same first choice ``completion_text`` reads, if present."""
    try:
        choice = (response.get("choices") or [])[0]
    except (AttributeError, IndexError, TypeError):
        return None
    if not isinstance(choice, dict):
        return None
    value = choice.get("finish_reason")
    if value is None:
        return None
    text = str(value).strip()
    return text or None


# --- images ----------------------------------------------------------------------------------------------------------

def size_edge(size_mode: str):
    return SIZE_MODES.get(str(size_mode or DEFAULT_SIZE_MODE), SIZE_MODES[DEFAULT_SIZE_MODE])


def target_size(width: int, height: int, max_edge) -> tuple[int, int]:
    width, height = int(width), int(height)
    if max_edge is None or width <= 0 or height <= 0:
        return width, height
    longest = max(width, height)
    if longest <= max_edge:
        return width, height
    scale = float(max_edge) / float(longest)
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def _data_url(pil, max_edge, quality: int) -> str:
    from PIL import Image  # noqa: PLC0415 - Pillow ships with ComfyUI

    copy = pil.convert("RGB") if pil.mode not in ("RGB", "L") else pil.copy()
    new_size = target_size(copy.width, copy.height, max_edge)
    if new_size != (copy.width, copy.height):
        copy = copy.resize(new_size, Image.LANCZOS)
    buffer = io.BytesIO()
    copy.save(buffer, format="JPEG", quality=max(1, min(100, int(quality or DEFAULT_QUALITY))))
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return "data:image/jpeg;base64," + encoded


def tensor_data_url(tensor, size_mode: str = DEFAULT_SIZE_MODE, quality: int = DEFAULT_QUALITY) -> str:
    """One ComfyUI IMAGE tensor as a JPEG data URL, proportion preserved."""
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    value = tensor
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    array = np.asarray(value)
    if array.ndim == 4:
        array = array[0]
    if array.ndim == 3 and array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
        array = np.transpose(array, (1, 2, 0))
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    if array.shape[-1] == 4:
        array = array[..., :3]
    if float(np.nanmax(array)) <= 1.0:
        array = np.clip(array, 0.0, 1.0) * 255.0
    array = np.clip(array, 0, 255).round().astype("uint8")
    return _data_url(Image.fromarray(array), size_edge(size_mode), quality)


def file_data_url(path, size_mode: str = DEFAULT_SIZE_MODE, quality: int = DEFAULT_QUALITY) -> str:
    """A stored original read into a temporary, resized data URL. The file is not modified."""
    from PIL import Image, ImageOps  # noqa: PLC0415

    with open(path, "rb") as handle:
        return bytes_data_url(handle.read(), size_mode, quality)


def bytes_data_url(data: bytes, size_mode: str = DEFAULT_SIZE_MODE,
                   quality: int = DEFAULT_QUALITY) -> str:
    """Encoded bytes (already verified against the manifest) as a resized JPEG data URL."""
    from PIL import Image, ImageOps  # noqa: PLC0415

    with Image.open(io.BytesIO(data)) as opened:
        opened.load()
        image = ImageOps.exif_transpose(opened)
        return _data_url(image, size_edge(size_mode), quality)


def data_url_sha256(data_url: str) -> str:
    return hashlib.sha256(str(data_url or "").encode("utf-8")).hexdigest()


def request_bytes(payload) -> int:
    return len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))


def request_limit_bytes(provider: str, override_mb: float = 0.0) -> int:
    try:
        megabytes = float(override_mb or 0)
    except (TypeError, ValueError):
        megabytes = 0.0
    if megabytes <= 0:
        megabytes = DEFAULT_REQUEST_LIMIT_MB.get(str(provider or ""),
                                                 DEFAULT_REQUEST_LIMIT_MB["OpenAI Compatible / Local"])
    return int(megabytes * 1024 * 1024)


def smaller_size_modes(size_mode: str) -> list:
    """The selected size followed by the smaller standard modes, never larger."""
    selected = str(size_mode or DEFAULT_SIZE_MODE)
    edge = size_edge(selected)
    if edge is None:
        return [selected, "1024 px", "768 px", "512 px"]
    order = ["1024 px", "768 px", "512 px"]
    result = [selected]
    for candidate in order:
        if SIZE_MODES[candidate] < edge and candidate not in result:
            result.append(candidate)
    return result


@dataclass
class ImageTransport:
    """Encoding result of one gallery image, kept for diagnostics."""

    code: str
    sha256: str
    data_url: str
    size_mode: str = DEFAULT_SIZE_MODE
    notes: list = field(default_factory=list)
