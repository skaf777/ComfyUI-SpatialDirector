"""Unified Cinematic Keyframes nodes.

``SpatialDirectorVisionDirectorV2`` composes the existing gallery store, the existing
multimodal director and the existing binding Resolver behind one node and publishes one
``KEYFRAME_DATA`` transport. ``SpatialDirectorKeyframeControlV2`` reads that transport and
calls the same execution path as the legacy Control node.

Nothing here adds a second API client, a second analysis parser, a second Resolver or a second
H3 guide mechanism. The four legacy nodes stay registered and unchanged.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import logging
import sys

from comfy_api.latest import io, ui
from comfy_execution.graph_utils import ExecutionBlocker
import comfy.model_management
import comfy.utils

from . import director_cache, autonomous as autonomous_module, autonomous_analysis
from . import autonomous_director
from . import photo_overrides as manual_photos
from . import library as store
from . import vision_client, vision_director
from .contracts import (BindingDocument, KeyframeContractError, build_keyframe_data,
                        load_keyframe_data)
from .nodes import (CATEGORY, CONTROL_HEADER, _tensor_digest, _timeline,
                    run_keyframe_control)
from .resolver import resolve
from .storyboard_repair import merge_micro_shots
from .validator import report as validation_report
from .validator import validate  # noqa: F401 - re-exported for symmetry with nodes.py

GALLERY_HEADER = "SPATIALDIRECTOR SHOT LIBRARY"
KEYFRAME_DATA_HEADER = "SPATIALDIRECTOR KEYFRAME DATA"
LOGGER = logging.getLogger("SpatialDirector.VisionDirectorV2")


def _active_identity(manifest: dict) -> list:
    """The content identity of the active gallery, independent of descriptions/analysis."""
    return [
        {
            "card_id": str(card.get("card_id") or ""),
            "code": str(card.get("code") or ""),
            "sha256": str(card.get("sha256") or ""),
        }
        for card in store.enabled_cards(manifest)
    ]


def _runtime_manifest(name: str, enabled: bool) -> dict:
    if name:
        return store.copy_manifest_for_runtime(name, enabled=bool(enabled))
    return {**store.empty_manifest_document(), "enabled": False}


def _effective_enabled(manifest: dict, enabled: bool) -> bool:
    if not enabled or manifest.get("present", False) is not True:
        return False
    if manifest.get("enabled", True) is False:
        return False
    return bool(store.enabled_cards(manifest))


def _validated_snapshot(frozen: dict, post: dict, effective_enabled: bool,
                        content_changed: bool) -> dict:
    """The manifest the model was actually shown, with stored analyses overlaid.

    The card list and identities always come from the frozen manifest; an analysis result is
    copied onto a card only when its ``card_id`` and ``sha256`` still match. When only a
    description or analysis changed this is the ordinary post-run snapshot; when the active
    composition changed the frozen identity is kept.
    """
    snapshot = copy.deepcopy(frozen)
    snapshot["enabled"] = bool(effective_enabled)
    snapshot["present"] = bool(frozen.get("present", False))
    post_cards = {
        str(card.get("card_id") or ""): card
        for card in (post.get("cards") or ())
        if isinstance(card, dict)
    }
    for card in snapshot.get("cards") or ():
        if not isinstance(card, dict):
            continue
        other = post_cards.get(str(card.get("card_id") or ""))
        if not other:
            continue
        if str(other.get("sha256") or "") != str(card.get("sha256") or ""):
            continue
        for field_name in ("analysis", "analysis_status", "analysis_cache_key", "description"):
            if field_name in other:
                card[field_name] = copy.deepcopy(other[field_name])
    snapshot["analysis_revision"] = int(
        post.get("analysis_revision", snapshot.get("analysis_revision", 0)) or 0)
    if not content_changed:
        snapshot["revision"] = int(post.get("revision", snapshot.get("revision", 0)) or 0)
        snapshot["content_revision"] = int(
            post.get("content_revision", snapshot.get("content_revision", 0)) or 0)
    else:
        snapshot["revision"] = int(frozen.get("revision", snapshot.get("revision", 0)) or 0)
        snapshot["content_revision"] = int(
            frozen.get("content_revision", snapshot.get("content_revision", 0)) or 0)
    return snapshot


def _snapshot_changes(name: str, frozen: dict, post: dict, active_cards: list) -> list:
    """Reasons the active gallery no longer matches the manifest that was sent."""
    reasons = []
    sent_identity = _active_identity(frozen)
    post_enabled = post.get("enabled", True) is not False and post.get("present", False) is True
    current_active = store.enabled_cards(post) if post_enabled else []
    current_identity = [
        {
            "card_id": str(card.get("card_id") or ""),
            "code": str(card.get("code") or ""),
            "sha256": str(card.get("sha256") or ""),
        }
        for card in current_active
    ]
    if sent_identity != current_identity:
        reasons.append("the active gallery cards changed while the request was in flight")
    elif name:
        library_name = store.resolve_library_name(frozen.get("library_id") or name)
        for card in active_cards:
            ok, reason = store.verify_card_file(library_name, card)
            if not ok:
                code = str(card.get("code") or card.get("card_id") or "?")
                reasons.append(f"{code}: {reason}")
    return reasons


def _gallery_diagnostics(name: str, frozen: dict, snapshot: dict, enabled: bool,
                         effective_enabled: bool, usage: dict, *, cache_hit: bool = False) -> str:
    cards = snapshot.get("cards") or []
    active = store.enabled_cards(snapshot) if effective_enabled else []
    lines = [
        GALLERY_HEADER,
        "",
        f"Gallery: {name or '(not assigned yet - add an image in the gallery)'}",
        f"Switch: {'ON' if enabled else 'OFF'}",
        f"Effective keyframes: {'ON' if effective_enabled else 'OFF'}",
        f"Revision: {snapshot.get('revision', 0)} "
        f"(content {snapshot.get('content_revision', 0)}, "
        f"analysis {snapshot.get('analysis_revision', 0)})",
        f"Cards: {len(cards)} total, {len(active)} active",
    ]
    if cache_hit:
        historical = usage.get("historical_usage") or {}
        lines.extend([
            f"References in original request: {int(historical.get('references') or 0)} "
            "(historical; no API request in this run)",
            f"Gallery images in original request: "
            f"{int(historical.get('cinematic_keyframes') or 0)} "
            "(historical; no API request in this run)",
            "Analysis entries persisted: 0",
        ])
    else:
        lines.extend([
            f"References sent: {int(usage.get('references') or 0)}",
            f"Gallery images sent: {int(usage.get('cinematic_keyframes') or 0)}",
            f"Analysis entries persisted: {int(usage.get('persisted_analysis') or 0)}",
        ])
    return "\n".join(lines)


def _keyframe_data_diagnostics(manifest: dict, bindings: BindingDocument,
                               enabled: bool) -> str:
    return "\n".join([
        KEYFRAME_DATA_HEADER,
        "",
        f"Schema: {bindings.schema}",
        f"Enabled: {'YES' if enabled else 'NO'}",
        f"Library: {manifest.get('library_id') or 'n/a'}",
        f"Bindings: {len(bindings.bindings)}",
    ])


class SpatialDirectorVisionDirectorV2(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return cls._schema()

    @classmethod
    def _schema(cls):
        return io.Schema(
            node_id="SpatialDirectorVisionDirectorV2",
            display_name="SpatialDirector Vision Director V2",
            category=CATEGORY,
            description="One multimodal directing node with the embedded cinematic photo "
                        "gallery. It sends the external SYSTEM_PROMPT, the optional external "
                        "KEYFRAME_SKILL, the scenario, ordinary references and the active "
                        "gallery photographs to an OpenAI-compatible model, stores the returned "
                        "image analysis, resolves the selected bindings and outputs one "
                        "KEYFRAME_DATA package for Keyframe Control V2. No built-in SKILL is "
                        "contained or loaded.",
            inputs=[
                io.String.Input("system_prompt", display_name="SYSTEM_PROMPT", multiline=True,
                                default="", force_input=True,
                                tooltip="External director SKILL. This is the system message; "
                                        "the node never adds artistic instructions to it."),
                io.String.Input("keyframe_skill", display_name="KEYFRAME_SKILL", multiline=True,
                                default="", force_input=True,
                                tooltip="External keyframe analysis and selection SKILL. "
                                        "Attached only while the gallery is active."),
                io.String.Input("storyboard_input", display_name="STORYBOARD_INPUT", multiline=True,
                                default="", force_input=True,
                                tooltip="The scenario and staging request."),
                io.String.Input("scene_json", display_name="SCENE_JSON", multiline=True, default="",
                                force_input=True, optional=True,
                                tooltip="Structured scene description. Its character map "
                                        "(char_id -> name -> Picture) is passed as data."),
                *[io.Image.Input(f"image_{index}", optional=True,
                                 tooltip=f"Optional visual reference <Picture {index}>.")
                  for index in range(1, 10)],
                io.String.Input("library", display_name="GALLERY ID", default="",
                                tooltip="Internal gallery identifier. It is assigned by the "
                                        "embedded gallery widget and needs no user input."),
                io.Boolean.Input("enabled", display_name="CINEMATIC KEYFRAMES", default=True,
                                 label_on="ON", label_off="OFF",
                                 tooltip="The single switch. OFF keeps the gallery and its "
                                         "stored descriptions, excludes the gallery from "
                                         "directing and emits KEYFRAME_DATA with enabled=false."),
                io.Combo.Input("provider", options=list(vision_client.PROVIDERS), default="DeepSeek",
                               display_name="PROVIDER"),
                io.String.Input("base_url", display_name="BASE URL",
                                default="https://api.deepseek.com/v1",
                                tooltip="OpenAI-compatible base URL, for example "
                                        "http://192.168.1.20:1234/v1 for a local server."),
                io.String.Input("model", display_name="MODEL", default="",
                                tooltip="Model id. Type it manually or use REFRESH MODELS."),
                io.String.Input("api_key", display_name="API KEY", default="",
                                tooltip="Bearer token. It is never written to diagnostics, the "
                                        "manifest, logs, KEYFRAME_DATA or exported data."),
                io.Float.Input("temperature", default=0.7, min=0.0, max=2.0, step=0.05,
                               display_name="TEMPERATURE"),
                io.Float.Input("top_p", default=0.95, min=0.0, max=1.0, step=0.01,
                               display_name="TOP P"),
                io.Int.Input("top_k", default=0, min=0, max=1000, step=1, display_name="TOP K",
                             tooltip="Sent only to OpenAI-compatible/local servers; 0 omits it."),
                io.Int.Input("max_tokens", default=8192, min=1, max=131072, step=1,
                             display_name="MAX TOKENS"),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, step=1,
                             display_name="SEED", tooltip="Seed for prompt generation. Changing it reuses saved photo descriptions."),
                io.Combo.Input("thinking", options=list(vision_director.THINKING_MODES),
                               default="AUTO", display_name="THINKING",
                               tooltip="Thinking mode for prompt generation. Autonomous photo "
                                       "descriptions use IMAGE ANALYSIS THINKING. AUTO uses the model default."),
                io.Int.Input("timeout", default=180, min=1, max=3600, step=1, display_name="TIMEOUT",
                             tooltip="Seconds allowed for one HTTP request."),
                io.Combo.Input("image_analysis_size",
                               options=list(vision_client.SIZE_MODES), default="1024 px",
                               display_name="IMAGE ANALYSIS SIZE",
                               tooltip="Long side of the temporary copy sent to the model. "
                                       "Originals are unchanged."),
                io.Int.Input("image_quality", default=90, min=10, max=100, step=1,
                             display_name="IMAGE QUALITY",
                             tooltip="JPEG quality of the temporary analysis copy."),
                io.Float.Input("max_request_mb", default=0.0, min=0.0, max=1024.0, step=1.0,
                               display_name="MAX REQUEST MB",
                               tooltip="0 uses a provider default. The node re-encodes images "
                                       "smaller before sending and never drops one."),
                io.Boolean.Input("autonomous", display_name="AUTONOMOUS", default=False, label_on="ON", label_off="OFF"),
                io.String.Input("autonomous_timeline", display_name="AUTONOMOUS_TIMELINE", optional=True, multiline=True, default="", force_input=True),
                io.Combo.Input("image_analysis_thinking", display_name="IMAGE ANALYSIS THINKING",
                               options=["OFF", *vision_client.DEEPSEEK_EFFORTS, "ON", "AUTO"], default="OFF", optional=True,
                               tooltip="Thinking for new photo descriptions. For DeepSeek, start with OFF, "
                                       "then select LOW, HIGH or MAX and run again to analyze unfinished photos. "
                                       "Completed descriptions are reused when only thinking changes."),
                io.String.Input("photo_choices", default="", optional=True, socketless=True,
                                dynamic_prompts=False, tooltip="Photo choices saved for each storyboard."),
            ],
            outputs=[
                io.String.Output(display_name="STORYBOARD_RESULT",
                                 tooltip="The director's answer with [KEYFRAME ANALYSIS] and "
                                         "[KEYFRAME BINDINGS] removed, ready for Render."),
                io.String.Output(display_name="KEYFRAME_DATA",
                                 tooltip="spatialdirector.keyframe_data/1: the validated gallery "
                                         "snapshot and its confirmed bindings in one string."),
                io.String.Output(display_name="DIAGNOSTICS",
                                 tooltip="Combined gallery, director and Resolver diagnostics."),
                io.String.Output(display_name="RAW_RESPONSE",
                                 tooltip="The model answer exactly as received."),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def fingerprint_inputs(cls, system_prompt="", keyframe_skill="", storyboard_input="",
                           scene_json="", library="", enabled=True, provider="DeepSeek",
                           base_url="", model="", api_key="", temperature=0.7, top_p=0.95,
                           top_k=0, max_tokens=8192, seed=0, thinking="AUTO", timeout=180,
                           image_analysis_size="1024 px", image_quality=90, max_request_mb=0.0,
                           autonomous=False, autonomous_timeline="", **kwargs):
        if autonomous and enabled and not str(autonomous_timeline or "").strip():
            return float("nan")
        images = [_tensor_digest(kwargs.get(f"image_{index}")) for index in range(1, 10)]
        name = str(library or "").strip()
        manifest = _runtime_manifest(name, bool(enabled))
        signature = store.content_signature(manifest, enabled=bool(enabled))
        return json.dumps({
            "autonomous": bool(autonomous),
            "autonomous_timeline": hashlib.sha256((autonomous_timeline or "").encode("utf-8")).hexdigest(),
            "autonomous_schema": autonomous_module.DATA_SCHEMA,
            "gallery": signature,
            "images": images,
            "texts": [hashlib.sha256((value or "").encode("utf-8")).hexdigest()
                      for value in (system_prompt, keyframe_skill, storyboard_input,
                                    "" if autonomous and enabled else scene_json)],
            "seed": seed,
            "connection": {
                "provider": provider,
                "base_url": base_url,
                "model": model,
                "api_key": hashlib.sha256((api_key or "").encode("utf-8")).hexdigest(),
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "max_tokens": max_tokens,
                "seed": seed,
                "thinking": thinking,
                "timeout": timeout,
                "image_analysis_size": image_analysis_size,
                "image_quality": image_quality,
                "max_request_mb": max_request_mb,
            },
        }, ensure_ascii=False, sort_keys=True)

    @classmethod
    def execute(cls, system_prompt, keyframe_skill, storyboard_input, scene_json=None,
                library="", enabled=True, provider="DeepSeek", base_url="", model="", api_key="",
                temperature=0.7, top_p=0.95, top_k=0, max_tokens=8192, seed=0, thinking="AUTO",
                timeout=180, image_analysis_size="1024 px", image_quality=90,
                max_request_mb=0.0, autonomous=False, autonomous_timeline="",
                image_analysis_thinking="OFF", photo_choices="", **kwargs) -> io.NodeOutput:
        node_id = getattr(getattr(cls, 'hidden', None), 'unique_id', None)
        server = sys.modules.get('server')
        instance = getattr(getattr(server, 'PromptServer', None), 'instance', None)
        def director_event(bindings, plan=None):
            if instance is not None:
                instance.send_sync('spatialdirector-autonomous-director', {
                    'node_id': node_id, 'library_id': str(library or '').strip(), 'bindings': bindings, 'plan': plan})
        if (autonomous and enabled and not str(autonomous_timeline or "").strip()
                and "[PHOTO_ROWS_V1]" in (keyframe_skill or "")):
            from . import photo_rows
            rows_raw = {}
            plan = None
            def show_plan(value):
                nonlocal plan
                plan = value
                director_event(value['slots'], value)
            try:
                rows_take = autonomous_module.parse_take_packet(storyboard_input)
                rows_manifest = _runtime_manifest(str(library or "").strip(), True)
                rows_options = dict(provider=provider, base_url=base_url, model=model,
                    temperature=temperature, top_p=top_p, top_k=top_k, max_tokens=max_tokens,
                    seed=seed, thinking=thinking, timeout=timeout, image_analysis_size=image_analysis_size,
                    image_quality=image_quality, max_request_mb=max_request_mb)
                photo_rows.check_settings(keyframe_skill, rows_options)
                rows_refs = autonomous_analysis.reference_context(storyboard_input, rows_take)
                rows_images = [kwargs.get(f"image_{i}") for i in range(1, 10)]
                analysis_options = {**rows_options, "thinking": image_analysis_thinking}
                rows_catalog = photo_rows.ready_catalog(rows_manifest, rows_refs, rows_images,
                                                       system_prompt, keyframe_skill, analysis_options)
                if rows_catalog is None:
                    progress = comfy.utils.ProgressBar(len(store.enabled_cards(rows_manifest)))
                    report, rows_catalog, _ = autonomous_analysis.analyze(
                        manifest=rows_manifest, take=rows_refs, images=rows_images,
                        system_prompt=system_prompt, keyframe_skill=keyframe_skill, api_key=api_key,
                        progress=progress.update_absolute, node_id=node_id, return_catalog=True,
                        interrupted=comfy.model_management.throw_exception_if_processing_interrupted,
                        **analysis_options)
                    if rows_catalog is None:
                        raise ValueError(report)
                rows_prompt, rows_data, rows_text = photo_rows.run(
                    rows_take, rows_manifest, rows_catalog, keyframe_skill, rows_options, api_key, rows_raw,
                    interrupted=comfy.model_management.throw_exception_if_processing_interrupted,
                    photo_choices=photo_choices, on_plan=show_plan)
            except (ValueError, KeyError, TypeError, IndexError, OSError, store.LibraryError, vision_client.VisionClientError) as exc:
                rows_prompt, rows_data = ExecutionBlocker(None), ExecutionBlocker(None)
                rows_text = "PHOTO ROWS / BLOCKED\n" + vision_client.redact(str(exc), api_key)
            return io.NodeOutput(rows_prompt, rows_data, rows_text,
                vision_client.redact(json.dumps(rows_raw, ensure_ascii=False), api_key),
                ui={"text": [rows_text], "sd_photo_plan": [plan]})
        director_event([])
        if autonomous and enabled:
            take = autonomous_module.parse_take_packet(storyboard_input)
            manifest = _runtime_manifest(str(library or "").strip(), True)
            if not str(autonomous_timeline or "").strip():
                progress = comfy.utils.ProgressBar(len(store.enabled_cards(manifest)))
                try:
                    director_skill = autonomous_director.skill_section(keyframe_skill)
                    result = autonomous_analysis.analyze(
                        manifest=manifest, take=autonomous_analysis.reference_context(storyboard_input, take),
                        images=[kwargs.get(f"image_{index}") for index in range(1, 10)],
                        system_prompt=system_prompt, keyframe_skill=keyframe_skill,
                        provider=provider, base_url=base_url, model=model, api_key=api_key,
                        temperature=temperature, top_p=top_p, top_k=top_k, max_tokens=max_tokens,
                        seed=seed, thinking=image_analysis_thinking, timeout=timeout,
                        image_analysis_size=image_analysis_size, image_quality=image_quality,
                        max_request_mb=max_request_mb, progress=lambda index, total: progress.update_absolute(index, total),
                        interrupted=comfy.model_management.throw_exception_if_processing_interrupted,
                        node_id=node_id, **({'return_catalog': True} if director_skill else {}))
                    if not director_skill:
                        text = result
                    else:
                        text, catalog, context_hash = result
                        if catalog is not None:
                            plan, raw, report, bindings = autonomous_director.run(
                                storyboard_input=storyboard_input, manifest=manifest, catalog=catalog,
                                context_hash=context_hash, skill=director_skill, provider=provider,
                                base_url=base_url, model=model, api_key=api_key,
                                temperature=temperature, top_p=top_p, top_k=top_k, max_tokens=max_tokens,
                                seed=0, thinking=thinking, timeout=timeout, max_request_mb=max_request_mb)
                            director_event([b for b in bindings if not b['alternative']])
                            text += '\n\n' + report
                            return io.NodeOutput(json.dumps(plan, ensure_ascii=False), ExecutionBlocker(None),
                                                 text, raw, ui=ui.PreviewText(text))
                except autonomous_director.InvalidPlan as error:
                    text = 'AUTONOMOUS — STAGE 2B\n' + vision_client.redact(str(error), api_key)
                    return io.NodeOutput(ExecutionBlocker(None), ExecutionBlocker(None), text, error.raw,
                                         ui=ui.PreviewText(text))
                except (OSError, vision_client.VisionClientError, store.LibraryError) as error:
                    text = 'AUTONOMOUS — STAGE 2B\nINVALID_PLAN\n' + vision_client.redact(str(error), api_key)
                except ValueError as error:
                    stage = 'STAGE 2B\nINVALID_PLAN' if '[AUTONOMOUS_DIRECTOR]' in str(keyframe_skill or '') else 'STAGE 2A\nCATALOG INCOMPLETE'
                    text = 'AUTONOMOUS — ' + stage + '\n' + vision_client.redact(str(error), api_key)
                    LOGGER.warning(text)
                return io.NodeOutput(ExecutionBlocker(None), ExecutionBlocker(None), text,
                                     ExecutionBlocker(None), ui=ui.PreviewText(text))
            timeline = autonomous_module.parse_autonomous_timeline(autonomous_timeline)
            data = autonomous_module.build_autonomous_keyframe_data(timeline, manifest, take)
            text = "MODE: AUTONOMOUS\nSTATUS: SUCCESS\nManual timeline; no LLM request."
            return io.NodeOutput(timeline["prompt"], data, text, "", ui=ui.PreviewText(text))
        if scene_json is None:
            raise ValueError("SCENE_JSON is required in the existing director mode")
        images = [kwargs.get(f"image_{index}") for index in range(1, 10)]
        name = str(library or "").strip()
        frozen = _runtime_manifest(name, bool(enabled))
        if not name:
            frozen["enabled"] = False
        gallery_switch = bool(enabled) and frozen.get("enabled", True) is not False
        active_cards = store.enabled_cards(frozen) if gallery_switch else []
        effective_enabled = _effective_enabled(frozen, bool(enabled)) and bool(active_cards)
        send_manifest = copy.deepcopy(frozen)
        send_manifest["enabled"] = bool(effective_enabled)

        cache_lines = []

        def note_cache(line: str) -> None:
            cache_lines.append(line)
            LOGGER.info(line)

        key_result = director_cache.make_request_key(
            system_prompt=system_prompt,
            keyframe_skill=keyframe_skill,
            storyboard_input=storyboard_input,
            scene_json=scene_json,
            reference_images=images,
            gallery_effective=bool(effective_enabled),
            library_id=str(frozen.get("library_id") or name),
            active_cards=active_cards,
            provider=provider,
            base_url=base_url,
            model=model,
            api_key=api_key,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            seed=seed,
            thinking=thinking,
            timeout=timeout,
            image_analysis_size=image_analysis_size,
            image_quality=image_quality,
            max_request_mb=max_request_mb,
        )
        cache = director_cache.get_v2_director_cache()
        cache_key = key_result.key
        cache_ok = False
        if cache_key is None:
            note_cache(director_cache.status_line(
                "BYPASS", reason=key_result.reason or "hash unavailable"))
        else:
            cache_ok, cache_reason = cache.availability()
            if not cache_ok:
                note_cache(director_cache.status_line("BYPASS", reason=cache_reason))
                cache_key = None
        flight = (cache.single_flight(cache_key)
                  if cache_key and cache_ok else contextlib.nullcontext())

        with flight:
            cached_payload = None
            read_reason = ""
            cache_hit = False
            if cache_key and cache_ok:
                try:
                    cached_payload, read_reason = cache.read_result(cache_key)
                except Exception as error:  # noqa: BLE001 - cache failure never blocks the node
                    cached_payload, read_reason = None, f"read failed ({type(error).__name__})"
            if cached_payload is not None:
                try:
                    director_result = director_cache.restore_cached_director_result(
                        cached_payload, key=cache_key, options=key_result.options,
                        api_key=api_key)
                    cache_hit = True
                    note_cache(director_cache.status_line("HIT", key=cache_key))
                except Exception as error:  # noqa: BLE001
                    cached_payload = None
                    read_reason = f"reason: corrupt entry ({type(error).__name__})"

            if cached_payload is None:
                if cache_key and cache_ok:
                    detail = "" if read_reason == "missing" else f"reason: {read_reason}"
                    note_cache(director_cache.status_line("MISS", key=cache_key, detail=detail))
                try:
                    director_result = vision_director.direct(
                        system_prompt=system_prompt,
                        keyframe_skill=keyframe_skill,
                        storyboard_input=storyboard_input,
                        scene_json=scene_json,
                        shot_library_json=json.dumps(send_manifest, ensure_ascii=False),
                        reference_images=images,
                        provider=provider,
                        base_url=base_url,
                        model=model,
                        api_key=api_key,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        max_tokens=max_tokens,
                        seed=seed,
                        thinking=thinking,
                        timeout=timeout,
                        image_analysis_size=image_analysis_size,
                        image_quality=image_quality,
                        max_request_mb=max_request_mb,
                    )
                except vision_director.VisionDirectorError as error:
                    raise ValueError(f"SpatialDirector Vision Director V2: {error}") from error

            post = _runtime_manifest(name, bool(enabled))
            change_reasons = (_snapshot_changes(name, frozen, post, active_cards)
                              if effective_enabled else [])
            content_changed = bool(change_reasons)
            snapshot = _validated_snapshot(frozen, post, effective_enabled and not content_changed,
                                           content_changed)
            if content_changed:
                snapshot["enabled"] = bool(effective_enabled)

            resolved = resolve(
                director_result.storyboard_result,
                json.dumps(snapshot, ensure_ascii=False),
                enabled=bool(effective_enabled and not content_changed),
            )
            if content_changed:
                note = ("SNAPSHOT GUARD: the active gallery changed while the request was in "
                        "flight; every keyframe binding from this run was excluded.")
                reasons_text = "; ".join(change_reasons)
                resolved.bindings = BindingDocument(
                    bindings=[],
                    library_id=str(snapshot.get("library_id") or ""),
                    library_revision=int(snapshot.get("revision") or 0),
                    library_content_revision=int(snapshot.get("content_revision") or 0),
                    storyboard_sha256=resolved.bindings.storyboard_sha256,
                    enabled=False,
                )
                resolved.accepted = []
                resolved.status = "SNAPSHOT CHANGED"
                resolved.report = {**resolved.report, "snapshot_changed": True,
                                   "snapshot_reasons": list(change_reasons)}
                resolved.diagnostics = "\n".join(
                    [resolved.diagnostics, "", note + " " + reasons_text])

            keyframe_data = build_keyframe_data(manifest=snapshot, bindings=resolved.bindings)
            effective_data_enabled = bool(resolved.bindings.enabled
                                          and snapshot.get("enabled", True) is not False)

            if cache_key and cache_ok and not cache_hit:
                eligible, eligible_reason = director_cache.storage_eligibility(
                    director_result=director_result,
                    resolved_status=resolved.status,
                    content_changed=content_changed,
                    api_key=api_key,
                )
                if eligible:
                    try:
                        payload = director_cache.payload_from_result(director_result)
                        written, write_reason = cache.write(cache_key, payload)
                    except Exception as error:  # noqa: BLE001
                        written, write_reason = False, f"write failed ({type(error).__name__})"
                    if written:
                        note_cache(director_cache.status_line("STORED", key=cache_key))
                    else:
                        note_cache(director_cache.status_line(
                            "NOT STORED", reason=write_reason))
                else:
                    note_cache(director_cache.status_line(
                        "NOT STORED", reason=eligible_reason))

        gallery_text = _gallery_diagnostics(
            name, frozen, snapshot, bool(enabled),
            bool(effective_enabled and not content_changed), director_result.usage,
            cache_hit=cache_hit)
        data_text = _keyframe_data_diagnostics(
            snapshot, resolved.bindings, effective_data_enabled)
        parts = [
            gallery_text,
            director_result.diagnostics,
            resolved.diagnostics,
            data_text,
        ]
        if cache_lines:
            parts.append("\n".join(cache_lines))
        combined = "\n\n".join(parts)
        if content_changed:
            combined += "\n\nSNAPSHOT GUARD\n" + "; ".join(change_reasons)
        storyboard = resolved.clean_storyboard
        if not effective_data_enabled:
            # Keyframe bindings address shots by id, so the edit list is only repaired without them.
            storyboard, repair_notes = merge_micro_shots(storyboard)
            if repair_notes:
                combined += "\n\nSTORYBOARD REPAIR\n" + "\n".join(repair_notes)
        return io.NodeOutput(
            storyboard,
            keyframe_data,
            combined,
            director_result.raw_response,
            ui=ui.PreviewText(combined),
        )


def _timeline_output(positive, document: dict, text: str, editor=None) -> io.NodeOutput:
    preview = {"text": [text], "sd_keyframe_timeline": [document]}
    if editor:
        preview["sd_photo_editor"] = [editor]
        for guide, original in zip(document['guides'], editor['originals']):
            if guide['card_id'] != original and guide.get('status') == 'APPLIED':
                guide['photo_source'] = 'user'
                text += f"\nManual photo: {guide['shot_id']} | Frame {guide['frame_index']} | {guide['code']}"
        preview['text'] = [text]
    return io.NodeOutput(
        positive,
        json.dumps(document, ensure_ascii=False, indent=2),
        text,
        ui=preview,
    )


class SpatialDirectorKeyframeControlV2(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SpatialDirectorKeyframeControlV2",
            display_name="SpatialDirector Keyframe Control V2",
            category=CATEGORY,
            description="Reads one KEYFRAME_DATA transport from Vision Director V2, validates "
                        "its gallery identity, revisions, image UUIDs and SHA256, resolves the "
                        "real frame_start of every shot from DEBUG_DATA and attaches the selected "
                        "images through the stock MiniMax H3 AddGuide node. OFF or a damaged "
                        "package returns the original conditioning unchanged.",
            inputs=[
                io.Conditioning.Input("positive"),
                io.Latent.Input("latent", tooltip="The AV latent from the same MiniMax H3 "
                                                  "conditioning node."),
                io.Vae.Input("vae", tooltip="MiniMax H3 video VAE used to encode the guides."),
                io.String.Input("keyframe_data", display_name="KEYFRAME_DATA", multiline=True,
                                default="", force_input=True,
                                tooltip="KEYFRAME_DATA from SpatialDirector Vision Director V2. "
                                        "It carries the gallery snapshot, the shared ON/OFF state "
                                        "and the confirmed bindings."),
                io.String.Input("debug_data", display_name="DEBUG_DATA", multiline=True, default="",
                                force_input=True, optional=True,
                                tooltip="DEBUG_DATA from the SpatialDirector Render that computed "
                                        "this take."),
                io.String.Input("spatial_facts_json", display_name="SPATIAL_FACTS_JSON", optional=True,
                                multiline=True, default="", force_input=True,
                                tooltip="Optional SPATIAL_FACTS_JSON from the same Render for the "
                                        "structured spatial check. Without it the check reports "
                                        "UNVERIFIED."),
                io.String.Input("photo_overrides", default="", optional=True,
                                tooltip="Photo numbers selected on the timeline."),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.String.Output(display_name="KEYFRAME_TIMELINE",
                                 tooltip="spatialdirector.keyframe_timeline/1: the resolved frame "
                                         "index and status of every binding."),
                io.String.Output(display_name="DIAGNOSTICS"),
            ],
        )

    @classmethod
    def execute(cls, positive, latent, vae, keyframe_data="", debug_data="",
                spatial_facts_json="", photo_overrides="") -> io.NodeOutput:
        try:
            raw = json.loads(keyframe_data)
        except (ValueError, TypeError):
            raw = None
        if isinstance(raw, dict) and raw.get("schema") == autonomous_module.DATA_SCHEMA:
            packet = autonomous_module.load_autonomous_keyframe_data(keyframe_data)
            packet, editor = manual_photos.autonomous_packet(packet, photo_overrides)
            result, document, text = autonomous_module.execute_autonomous(positive, latent, vae, packet)
            return _timeline_output(result, document, text, editor)

        try:
            packet = load_keyframe_data(keyframe_data)
        except KeyframeContractError as error:
            document = _timeline({}, [], enabled=False, notes=[str(error)])
            text = "\n".join([CONTROL_HEADER, "", "Status: ERROR", str(error),
                              "The conditioning is returned unchanged."])
            return _timeline_output(positive, document, text)

        manifest = packet.manifest
        if not packet.enabled or not packet.bindings.enabled:
            result_positive, document, text = run_keyframe_control(
                positive, latent, vae, manifest, packet.bindings, debug_data,
                spatial_facts_json, enabled=False, include_take=True)
            return _timeline_output(result_positive, document, text)

        bindings, editor = manual_photos.shot_bindings(packet, photo_overrides, debug_data)
        result_positive, document, text = run_keyframe_control(
            positive, latent, vae, manifest, bindings, debug_data,
            spatial_facts_json, enabled=True, include_take=True)
        return _timeline_output(result_positive, document, text, editor)
