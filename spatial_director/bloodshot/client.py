"""Exchange with the Bloodshot service: one JSON request, one .npz answer.

Request   POST <server>/previs, application/json, schema REQUEST_SCHEMA. "entities" holds the finished geometry
          of the scene, built by the same code that draws the clay previs, so the service measures nothing itself.
Answer    a NumPy .npz archive (no pickles) with
            frames  uint8 [authored frames, height, width], grey; a fourth axis of 3 colours is accepted too
            meta    uint8 bytes of a UTF-8 JSON object, schema RESULT_SCHEMA:
                      camera  a spatialdirector.camera/1 document with the shots, object_tracks and
                              character_actions that were actually rendered
                      notes   list of short strings for the person (optional)
Render writes every motion keyframe into the prompt, so the service should send only the keyframes that
the linear interpolation between them needs, not one per frame.
A failure is any other HTTP status with a JSON object {"error": "..."}.
"""

import base64
import io
import json
import math
import threading
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

from ..camera import CAMERA_CLOSE, CAMERA_OPEN, CAMERA_SCHEMA, read_camera, split_camera
from ..character_motion import held_by
from ..projection import scene_entities
from ..render import build_mesh, character_palette, opaque_components, uses_visual_proxy, visual_proxy_mesh

REQUEST_SCHEMA = "spatialdirector.bloodshot_request/1"
RESULT_SCHEMA = "spatialdirector.bloodshot_result/1"
FPS = 24
TIMEOUT_S = 1800
MAX_ANSWER_BYTES = 2 << 30
MAX_PHOTOS = 4
PHOTO_SIDE = 1024
LIT = 0.80   # grey of a lit face of a mannequin, which shows the colour of the palette itself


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


def _numbers(values, digits=4):
    return [round(float(value), digits) for value in values]


def _mesh(entity, local):
    """Triangles wound outwards, in metres; `local` turns them into the body's axes (-right, up, -forward)."""
    mesh = visual_proxy_mesh(entity) if uses_visual_proxy(entity) and not opaque_components(entity) else build_mesh([entity])
    points, triangles = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.triangles).astype(int)
    a, b, c = (points[triangles[:, n]] for n in range(3))
    inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), np.asarray(mesh.normals, dtype=np.float64)) < 0
    triangles[inward] = triangles[inward][:, [0, 2, 1]]
    if local:
        axes = np.array([[-value for value in entity.right], entity.up, [-value for value in entity.forward]])
        points = (points - np.asarray(entity.center)) @ axes.T
    return {"v": np.round(points, 4).tolist(), "t": triangles.tolist()}


def scene_geometry(scene):
    """Every visible entity of the scene as plain numbers."""
    result = []
    entities = scene_entities(scene, [])
    people = {item.get("char_id") or item.get("object_id"): item for item in scene.get("characters") or [] if isinstance(item, dict)}
    for entity in entities:
        if entity.kind == "placeholder" or (entity.is_character and not entity.present):
            continue
        item = {"id": entity.key, "name": entity.label, "about": entity.description, "center": _numbers(entity.center),
                "kind": "human" if entity.is_human else "object" if entity.is_rigid else
                        entity.kind if entity.kind in ("wall", "opening") else "prop",
                "half": _numbers(entity.half), "yaw": round(float(entity.orientation_deg), 4)}
        if entity.is_human:
            # The eye line and the level it is counted from tell a sitting body from a standing one.
            source = people.get(entity.key) or {}
            sync = source.get("sync") if isinstance(source.get("sync"), dict) else {}
            start = next((sync[name] for name in ("storyboard_take_start", "storyboard_initial") if isinstance(sync.get(name), dict)), {})
            item.update(eye=source.get("eye_height_m"), ground=start.get("y"))
        holder = held_by(entity, entities)
        if entity.is_rigid:
            item["held_by"] = holder.key if holder is not None else None
        if entity.is_character:
            item.update(pitch=round(float(entity.pitch_deg), 4), roll=round(float(entity.roll_deg), 4),
                        right=_numbers(entity.right, 6), up=_numbers(entity.up, 6), forward=_numbers(entity.forward, 6))
        elif entity.kind != "opening":
            item["solids"] = [{"shape": primitive, "center": _numbers(center), "half": _numbers(half),
                               "yaw": round(math.degrees(math.atan2(forward[0], forward[2])), 4)}
                              for primitive, center, half, _, forward in opaque_components(entity)]
        if entity.kind != "opening":
            item["mesh"] = _mesh(entity, entity.is_character)
        result.append(item)
    return result


def photographs(images):
    """Pictures of the place as [kind, base64], small enough for a language model to read at once."""
    result = []
    for image in images:
        for frame in np.asarray(image, dtype=np.float32):
            picture = Image.fromarray((np.clip(frame[..., :3], 0, 1) * 255).round().astype(np.uint8))
            picture.thumbnail((PHOTO_SIDE, PHOTO_SIDE), Image.LANCZOS)
            buffer = io.BytesIO()
            picture.save(buffer, "JPEG", quality=92)
            result.append(["jpeg", base64.b64encode(buffer.getvalue()).decode()])
    return result[:MAX_PHOTOS]


def build_request(storyboard_result, scene_json, duration, width, height, action="", photos=(), decor_seed=0):
    try:
        scene = json.loads(scene_json)
    except (TypeError, json.JSONDecodeError) as error:
        raise BloodshotError(f"SCENE_JSON не читается: {error}. (SCENE_JSON is not valid JSON.)") from error
    if not isinstance(scene, dict):
        raise BloodshotError("SCENE_JSON не содержит сцену. (SCENE_JSON does not hold a scene object.)")
    if not duration > 0:
        raise BloodshotError("Длительность дубля должна быть больше нуля. (DURATION must be positive.)")
    return {"schema": REQUEST_SCHEMA, "scene": scene, "entities": scene_geometry(scene), "duration_s": float(duration), "fps": FPS,
            "width": int(width), "height": int(height), "storyboard": storyboard_result or "",
            "action": (action or "").strip(), "photos": photographs(photos), "decor_seed": int(decor_seed), "tint": True}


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


def _coloured(frames, painted, scene):
    """Grey clay with everybody in the colour that the prompt names for him: the clay render's own palette."""
    palette = character_palette(scene_entities(scene, []))
    tint = np.ones((32, 3), np.float32)
    for number, key in enumerate(painted[:31]):
        if key in palette:
            tint[number + 1] = np.asarray(palette[key], np.float32) / LIT
    # Two bytes of a pixel, its grey and who is seen in it, choose one of 256 x 256 colours.
    who = np.arange(256)
    share = np.minimum(who % 8, 4)[:, None] / 4.0
    table = np.arange(256)[:, None, None] * (1 - share + share * tint[who // 8])[None]
    table = np.clip(table + 0.5, 0, 255).astype(np.uint8).reshape(-1, 3)
    result = np.empty((len(frames), *frames.shape[2:], 3), np.uint8)
    for number, (grey, seen) in enumerate(frames):
        result[number] = table[grey.astype(np.int32) * 256 + seen]
    return result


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
    if frames.shape == (count, 2, *expected[1:3]):
        frames = _coloured(frames, meta.get("painted") or [], document["scene"])
    elif frames.shape == expected[:3]:
        frames = np.broadcast_to(frames[..., None], expected)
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
