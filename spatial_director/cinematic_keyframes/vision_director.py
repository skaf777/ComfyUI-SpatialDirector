"""SpatialDirector Vision Director: one multimodal directing request.

The node owns transport, image labelling, request sizing, analysis persistence and diagnostics.
It owns no directing rules. The system instruction is ``system_prompt``; the keyframe-analysis
and keyframe-selection instruction is ``keyframe_skill``. This module never reads a built-in
skill file and never appends artistic rules of its own.

Off behaviour is explicit: when the shared gallery switch is OFF or the gallery has no active
card, no gallery image is sent, ``keyframe_skill`` is not attached, no analysis is run and no
binding is produced.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from . import library as store
from . import vision_analysis, vision_client
from .contracts import sha256_text

DIRECTOR_HEADER = "SPATIALDIRECTOR VISION DIRECTOR"

PROVIDERS = vision_client.PROVIDERS
THINKING_MODES = ("AUTO", "ON", "OFF")


class VisionDirectorError(RuntimeError):
    """The request cannot be formed or the server cannot answer it."""


@dataclass
class DirectorResult:
    storyboard_result: str
    shot_library_json: str
    diagnostics: str
    raw_response: str
    notes: list = field(default_factory=list)
    snapshot: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)
    finish_reason: str | None = None


def _error(message: str):
    raise VisionDirectorError(str(message))


def _shot_library_document(text: str) -> tuple[dict, list]:
    if not (text or "").strip():
        return {}, []
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        return {}, [f"SHOT_LIBRARY_JSON is not valid JSON ({error.msg}); the gallery is inactive"]
    if not isinstance(payload, dict):
        return {}, ["SHOT_LIBRARY_JSON does not hold a JSON object; the gallery is inactive"]
    return payload, []


def _gallery_is_enabled(manifest: dict) -> bool:
    return manifest.get("enabled", True) is not False and manifest.get("present", True) is not False


def _check_pictures(characters: dict, reference_count: int) -> None:
    problems = []
    for char_id, entry in characters.items():
        picture = entry.get("picture")
        if picture is None:
            continue
        if picture < 1 or picture > reference_count:
            problems.append(f"{char_id} is bound to <Picture {picture}> but "
                            f"{reference_count} reference image(s) are connected")
    if problems:
        _error("the character map contradicts the connected reference images: "
               + "; ".join(problems)
               + ". Connect the matching references or correct SCENE_JSON; the node does not "
                 "silently change the mapping.")


def _media(manifest: dict, reference_images, size_mode: str, quality: int, gallery_cards):
    """Encode every image, verify every stored original and keep the gallery order."""
    references, reference_hashes = [], []
    for tensor in reference_images or ():
        if tensor is None:
            continue
        data_url = vision_client.tensor_data_url(tensor, size_mode, quality)
        references.append((f"<Picture {len(references) + 1}>", data_url))
        reference_hashes.append(vision_client.data_url_sha256(data_url))

    gallery = []
    library_name = str(manifest.get("library_id") or "")
    for card in gallery_cards or ():
        code = str(card.get("code") or card.get("card_id") or "?")
        if not library_name:
            _error("the gallery manifest has no library_id; reopen the Shot Library node")
        ok, reason = store.verify_card_file(library_name, card)
        if not ok:
            _error(f"{code}: {reason}. The gallery image is never skipped silently.")
        path = store.image_path(library_name, card)
        data = path.read_bytes()
        expected = str(card.get("sha256") or "")
        if expected and store.sha256_bytes(data) != expected:
            _error(f"{code}: the image changed after it was verified; it is not sent")
        data_url = vision_client.bytes_data_url(data, size_mode, quality)
        gallery.append((code, data_url, card, path))
    return references, reference_hashes, gallery


def _content(storyboard_input: str, scene_json: str, characters: dict, references, gallery) -> list:
    content = [{"type": "text", "text": storyboard_input or ""}]
    if (scene_json or "").strip():
        content.append({"type": "text",
                        "text": "[SCENE JSON]\n" + scene_json.strip() + "\n[/SCENE JSON]"})
    if gallery and characters:
        content.append({"type": "text", "text": "[CHARACTER MAP]\n"
                        + json.dumps(characters, ensure_ascii=False, sort_keys=True)})
    for label, data_url in references:
        content.append({"type": "text", "text": label})
        content.append({"type": "image_url", "image_url": {"url": data_url}})
    for code, data_url, _card, _path in gallery:
        content.append({"type": "text", "text": f"<Cinematic Keyframe {code}>"})
        content.append({"type": "image_url", "image_url": {"url": data_url}})
    return content


def _payload(model: str, system_text: str, content: list, *, provider: str, temperature: float,
             top_p: float, top_k: int, max_tokens: int, seed: int, thinking: str):
    messages = [{"role": "system", "content": system_text},
                {"role": "user", "content": content}]
    return vision_client.build_payload(
        model, messages, temperature=temperature, top_p=top_p, max_tokens=max_tokens,
        provider=provider, thinking=thinking, seed=seed, top_k=top_k)


def _diagnostics(*, status: str, provider: str, base_url: str, model: str, reference_count: int,
                 gallery_count: int, size_mode: str, quality: int, payload_bytes: int,
                 limit_bytes: int, analysis, persisted: list, notes, system_length: int,
                 skill_length: int) -> str:
    lines = [
        DIRECTOR_HEADER,
        "",
        f"Status: {status}",
        f"Provider: {provider}",
        f"Base URL: {base_url}",
        f"Model: {model or '(not set)'}",
        f"System instruction: {system_length} characters (external)",
        f"Keyframe instruction: {skill_length} characters (external)",
        f"Reference images: {reference_count}",
        f"Cinematic keyframes: {gallery_count}",
        f"Image analysis size: {size_mode}, JPEG quality {quality}",
        f"Request estimate: {payload_bytes} bytes of {limit_bytes} bytes",
        "API key: not logged",
    ]
    if analysis is not None:
        lines.append(f"Analysis entries accepted: {len(analysis.entries)}")
        lines.append(f"Analysis entries stored: {len(persisted)}")
        for error in analysis.errors:
            lines.append(f"Analysis error: {error}")
        for note in analysis.notes:
            lines.append(f"Analysis note: {note}")
    for note in notes or ():
        lines.append(f"Note: {note}")
    return "\n".join(lines)


def direct(*, system_prompt: str, keyframe_skill: str, storyboard_input: str, scene_json: str,
           shot_library_json: str, reference_images=(), provider: str = "DeepSeek",
           base_url: str = "", model: str = "", api_key: str = "", temperature: float = 0.7,
           top_p: float = 0.95, top_k: int = 0, max_tokens: int = 8192, seed: int = 0,
           thinking: str = "AUTO", timeout: int = 180,
           image_analysis_size: str = vision_client.DEFAULT_SIZE_MODE,
           image_quality: int = vision_client.DEFAULT_QUALITY, max_request_mb: float = 0.0,
           chat=None) -> DirectorResult:
    """Run one directing request. Errors never become STORYBOARD_RESULT text."""
    provider = str(provider or "").strip()
    if provider not in PROVIDERS:
        _error(f"PROVIDER {provider!r} is not supported; use one of {', '.join(PROVIDERS)}")
    if not (system_prompt or "").strip():
        _error("system_prompt is empty. Connect the external director skill to SYSTEM PROMPT; "
               "this node has no built-in directing prompt.")
    if str(image_analysis_size) not in vision_client.SIZE_MODES:
        _error(f"IMAGE ANALYSIS SIZE {image_analysis_size!r} is not one of "
               f"{', '.join(vision_client.SIZE_MODES)}")
    if str(thinking or "AUTO").strip().upper() not in THINKING_MODES:
        _error(f"THINKING {thinking!r} is not one of {', '.join(THINKING_MODES)}")

    manifest, manifest_notes = _shot_library_document(shot_library_json)
    gallery_enabled = _gallery_is_enabled(manifest)
    active_cards = store.enabled_cards(manifest) if gallery_enabled else []
    if active_cards and not (keyframe_skill or "").strip():
        _error("the gallery is active but keyframe_skill is empty. Connect the external "
               "keyframe skill; this node has no built-in keyframe instruction.")

    characters, scene_notes = vision_analysis.character_map(scene_json)
    connected = [image for image in (reference_images or ()) if image is not None]
    if characters:
        _check_pictures(characters, len(connected))

    provider = str(provider or "").strip()
    base_url = str(base_url or "").strip() or vision_client.DEFAULT_BASE_URLS.get(provider, "")
    model = str(model or "").strip()
    if not model:
        _error("MODEL is empty. Type the model id or use REFRESH MODELS in the node.")
    if not base_url:
        _error("BASE URL is empty")

    analysis = None
    persisted = []
    notes = list(manifest_notes) + list(scene_notes)
    size_mode = str(image_analysis_size)
    actual_size = size_mode
    limit_bytes = vision_client.request_limit_bytes(provider, max_request_mb)
    chat = chat or vision_client.post_chat

    payload = None
    system_text = ""
    while True:
        references, reference_hashes, gallery = _media(manifest, connected, actual_size,
                                                       image_quality, active_cards)
        system_text = (system_prompt or "").strip()
        if gallery:
            system_text += "\n\n" + (keyframe_skill or "").strip()
        content = _content(storyboard_input, scene_json, characters, references, gallery)
        payload, _extras = _payload(
            model, system_text, content, provider=provider, temperature=temperature, top_p=top_p,
            top_k=top_k, max_tokens=max_tokens, seed=seed, thinking=thinking)
        payload_bytes = vision_client.request_bytes(payload)
        if payload_bytes <= limit_bytes:
            break
        candidates = vision_client.smaller_size_modes(actual_size)
        if len(candidates) <= 1:
            _error(f"the request is {payload_bytes} bytes, above the {limit_bytes}-byte limit, "
                   f"and IMAGE ANALYSIS SIZE is already {actual_size}. Lower the size, raise "
                   f"MAX REQUEST MB or reduce the number of images; no photograph is dropped.")
        actual_size = candidates[1]
        notes.append(f"the request was {payload_bytes} bytes, above the {limit_bytes}-byte "
                     f"limit; images were re-encoded at {actual_size}")

    if actual_size != size_mode:
        notes.append(f"IMAGE ANALYSIS SIZE {size_mode} was reduced to {actual_size} for this "
                     f"request; the stored originals are unchanged")

    response, request_notes = chat(base_url, payload, api_key, timeout)
    notes.extend(request_notes)
    raw_response, completion_notes = vision_client.completion_text(response)
    finish_reason = vision_client.completion_finish_reason(response)
    notes.extend(completion_notes)

    skill_hash = sha256_text(keyframe_skill or "")
    if active_cards:
        analysis = vision_analysis.analyze_response(
            raw_response, active_cards, characters, provider=provider, model=model,
            skill_hash=skill_hash, reference_hashes=reference_hashes,
            image_analysis_size=actual_size, image_quality=image_quality)
        notes.extend(analysis.errors)
        if analysis.entries:
            manifest_stored, persist_notes, stored = vision_analysis.persist_analysis(
                str(manifest.get("library_id") or ""), analysis.entries)
            notes.extend(persist_notes)
            persisted = analysis.entries[:stored] if stored else []
            if manifest_stored:
                manifest = manifest_stored
    elif vision_analysis.find_analysis_block(raw_response).found:
        notes.append("the answer carried a [KEYFRAME ANALYSIS] block while the gallery was "
                     "inactive; it was removed and not stored")

    storyboard_result = vision_analysis.strip_analysis_block(raw_response)
    if not storyboard_result.strip():
        _error("the model answer contains no storyboard after the service block was removed")

    if str(manifest.get("library_id") or ""):
        try:
            snapshot = store.copy_manifest_for_runtime(str(manifest.get("library_id")),
                                                       enabled=gallery_enabled)
        except store.LibraryError:
            snapshot = {**manifest, "present": bool(manifest.get("present", True)),
                        "enabled": gallery_enabled}
    else:
        snapshot = {**manifest, "present": False, "enabled": False,
                    "cards": list(manifest.get("cards") or [])}

    diagnostics = _diagnostics(
        status="COMPLETE",
        provider=provider,
        base_url=base_url,
        model=model,
        reference_count=len(references),
        gallery_count=len(gallery),
        size_mode=actual_size,
        quality=int(image_quality),
        payload_bytes=vision_client.request_bytes(payload),
        limit_bytes=limit_bytes,
        analysis=analysis,
        persisted=persisted,
        notes=notes,
        system_length=len(system_prompt or ""),
        skill_length=len(keyframe_skill or "") if active_cards else 0,
    )
    return DirectorResult(
        storyboard_result=storyboard_result,
        shot_library_json=json.dumps(snapshot, ensure_ascii=False),
        diagnostics=diagnostics,
        raw_response=raw_response,
        notes=notes,
        snapshot=snapshot,
        usage={
            "references": len(references),
            "cinematic_keyframes": len(gallery),
            "request_bytes": vision_client.request_bytes(payload),
            "request_limit_bytes": limit_bytes,
            "image_analysis_size": actual_size,
            "persisted_analysis": len(persisted),
        },
        finish_reason=finish_reason,
    )
