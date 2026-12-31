"""Exchange with the Bloodshot service: one JSON request, one .npz answer.

Request   POST <server>/previs, application/json, schema REQUEST_SCHEMA.
Answer    a NumPy .npz archive (no pickles) with
            frames  uint8 [authored frames, height, width, 3]
            meta    uint8 bytes of a UTF-8 JSON object, schema RESULT_SCHEMA:
                      camera  a spatialdirector.camera/1 document with the shots, object_tracks and
                              character_actions that were actually rendered
                      notes   list of short strings for the person (optional)
Render writes every motion keyframe into the prompt, so the service should send only the keyframes that
the linear interpolation between them needs, not one per frame.
A failure is any other HTTP status with a JSON object {"error": "..."}.
"""

import io
import json
import threading
import urllib.error
import urllib.request

import numpy as np

from ..camera import CAMERA_CLOSE, CAMERA_OPEN, CAMERA_SCHEMA, read_camera, split_camera

REQUEST_SCHEMA = "spatialdirector.bloodshot_request/1"
RESULT_SCHEMA = "spatialdirector.bloodshot_result/1"
FPS = 24
TIMEOUT_S = 900
MAX_ANSWER_BYTES = 2 << 30


class BloodshotError(ValueError):
    pass


def service_url(server):
    """http://host:port of what the person typed; a bare "192.168.1.50:8765" is enough."""
    text = (server or "").strip().rstrip("/")
    if not text:
        raise BloodshotError("BLOODSHOT включён, но поле SERVER пустое. Впишите адрес компьютера с Bloodshot или "
                             "выключите BLOODSHOT. (BLOODSHOT is ON but SERVER is empty.)")
    if "://" not in text:
        text = "http://" + text
    if not text.startswith(("http://", "https://")):
        raise BloodshotError(f"Адрес SERVER должен начинаться с http:// : {server!r}. (SERVER must be an http address.)")
    return text


def build_request(storyboard_result, scene_json, duration, width, height, action=""):
    try:
        scene = json.loads(scene_json)
    except (TypeError, json.JSONDecodeError) as error:
        raise BloodshotError(f"SCENE_JSON не читается: {error}. (SCENE_JSON is not valid JSON.)") from error
    if not isinstance(scene, dict):
        raise BloodshotError("SCENE_JSON не содержит сцену. (SCENE_JSON does not hold a scene object.)")
    if not duration > 0:
        raise BloodshotError("Длительность дубля должна быть больше нуля. (DURATION must be positive.)")
    return {"schema": REQUEST_SCHEMA, "scene": scene, "duration_s": float(duration), "fps": FPS,
            "width": int(width), "height": int(height), "storyboard": storyboard_result or "",
            "action": (action or "").strip()}


def _post(url, body, timeout):
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    # A local service must not be looked up through a system proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as answer:
            data = answer.read(MAX_ANSWER_BYTES + 1)
    except urllib.error.HTTPError as error:
        try:
            reason = str(json.loads(error.read(65536).decode("utf-8"))["error"])
        except (ValueError, KeyError, TypeError):
            reason = f"HTTP {error.code}"
        raise BloodshotError(f"Bloodshot не смог сделать превиз: {reason}") from error
    except OSError as error:
        reason = getattr(error, "reason", error)
        raise BloodshotError(f"Bloodshot не отвечает по адресу {url}: {reason}. Проверьте, что тот компьютер включён и "
                             "служба запущена, или выключите BLOODSHOT. (The Bloodshot service did not answer.)") from error
    if len(data) > MAX_ANSWER_BYTES:
        raise BloodshotError("Ответ Bloodshot слишком большой. (The Bloodshot answer is too large.)")
    return data


def post(server, document, timeout=TIMEOUT_S, check_cancel=None):
    """Send one request; `check_cancel` runs twice a second and may raise to stop waiting."""
    url = service_url(server) + "/previs"
    body = json.dumps(document, ensure_ascii=False).encode("utf-8")
    box = {}

    def work():
        try:
            box["data"] = _post(url, body, timeout)
        except BaseException as error:  # handed to the waiting thread below
            box["error"] = error

    thread = threading.Thread(target=work, name="bloodshot-request", daemon=True)
    thread.start()
    while thread.is_alive():
        thread.join(0.5)
        if check_cancel is not None:
            check_cancel()
    if "error" in box:
        raise box["error"]
    return box["data"]


def read_result(data, document):
    """(frames uint8, camera document or None, notes) of a checked answer."""
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            frames, raw = archive["frames"], archive["meta"]
        meta = json.loads(raw.astype(np.uint8).tobytes().decode("utf-8"))
    except (OSError, ValueError, KeyError, EOFError) as error:
        raise BloodshotError(f"Ответ Bloodshot не читается: {error}. (The Bloodshot answer is unreadable.)") from error
    if not isinstance(meta, dict) or meta.get("schema") != RESULT_SCHEMA:
        raise BloodshotError(f"Bloodshot ответил в другом формате, нужен {RESULT_SCHEMA}. Обновите службу Bloodshot.")
    count = max(1, round(document["duration_s"] * document["fps"]))
    expected = (count, document["height"], document["width"], 3)
    if frames.dtype != np.uint8 or frames.shape != expected:
        raise BloodshotError(f"Bloodshot прислал кадры {frames.dtype} {frames.shape}, а нужны uint8 {expected}.")
    camera = meta.get("camera")
    if camera is not None and not (isinstance(camera, dict) and isinstance(camera.get("shots"), list) and camera["shots"]):
        raise BloodshotError("Bloodshot не описал свою камеру. (The answer has no camera shots.)")
    notes = meta.get("notes") or []
    return frames, camera, [str(note) for note in notes] if isinstance(notes, list) else [str(notes)]


def merge_storyboard(storyboard_result, camera, duration):
    """The storyboarder's text with the camera block replaced by the rendered camera and motion."""
    if camera is None:
        return storyboard_result
    prompt, _ = split_camera(storyboard_result)
    document = {"schema": CAMERA_SCHEMA, "duration_s": float(duration), "aspect_ratio": "16:9", **camera}
    text = f"{prompt}\n\n{CAMERA_OPEN}\n\n{json.dumps(document, ensure_ascii=False, indent=1)}\n\n{CAMERA_CLOSE}\n"
    read_camera(text)  # a camera the Render node cannot read fails here, with the same message
    return text
