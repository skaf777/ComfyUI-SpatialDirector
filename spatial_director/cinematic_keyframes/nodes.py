"""SpatialDirector Cinematic Keyframes and Vision Director nodes.

SpatialDirector Shot Library                 (gallery -> runtime manifest)
SpatialDirector Vision Director              (multimodal directing -> storyboard + analysis)
SpatialDirector Keyframe Resolver            (storyboard result -> clean result + bindings)
SpatialDirector Cinematic Keyframe Control   (bindings + DEBUG_DATA -> native H3 guides)

None of them renders, re-projects, re-times or re-solves a camera. The shot boundaries come
from the ``frame_start`` values SpatialDirector Render already wrote into ``DEBUG_DATA``.
"""

from __future__ import annotations

import hashlib
import json

from comfy_api.latest import io, ui

from . import library as store
from . import vision_client, vision_director
from .contracts import KeyframeContractError, load_bindings, timeline_document
from .resolver import resolve
from .validator import report as validation_report
from .validator import validate

CATEGORY = "SpatialDirector"

CONTROL_HEADER = "SPATIALDIRECTOR CINEMATIC KEYFRAMES"


def _tensor_digest(value) -> str:
    if value is None:
        return ""
    try:
        tensor = value
        if hasattr(tensor, "detach"):
            tensor = tensor.detach()
        if hasattr(tensor, "cpu"):
            tensor = tensor.cpu()
        return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()[:32]
    except Exception:
        try:
            return hashlib.sha256(repr((getattr(value, "shape", None),
                                        float(value.sum()))).encode()).hexdigest()[:32]
        except Exception:
            return repr(id(value))


class SpatialDirectorShotLibrary(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SpatialDirectorShotLibrary",
            display_name="SpatialDirector Shot Library",
            category=CATEGORY,
            description="A persistent gallery of cinematic photographs. Drag images into the "
                        "gallery, or use ADD IMAGES; every image receives a permanent K-code and "
                        "a content hash. The single CINEMATIC KEYFRAMES switch travels in "
                        "SHOT_LIBRARY_JSON to the Vision Director, Resolver and Control nodes. "
                        "The gallery is stored under ComfyUI/input and survives restarts.",
            inputs=[
                io.String.Input("storyboard_input", display_name="STORYBOARD_INPUT", multiline=True,
                                default="",
                                tooltip="The directing request. Returned unchanged; this node "
                                        "does not inject instructions."),
                io.String.Input("library", display_name="GALLERY ID", default="",
                                tooltip="Internal gallery identifier. It is created and kept by "
                                        "the gallery widget and needs no user input. Old workflows "
                                        "keep the gallery name they already stored."),
                io.Boolean.Input("enabled", display_name="CINEMATIC KEYFRAMES", default=True,
                                 label_on="ON", label_off="OFF",
                                 tooltip="The shared switch, also shown in the gallery. OFF keeps "
                                         "the photographs and their stored descriptions but "
                                         "excludes the gallery from directing."),
            ],
            outputs=[
                io.String.Output(display_name="STORYBOARD_INPUT",
                                 tooltip="The request, unchanged."),
                io.String.Output(display_name="SHOT_LIBRARY_JSON",
                                 tooltip="The runtime manifest: internal gallery id, revisions, "
                                         "the shared switch and the cards with their analyses."),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, storyboard_input="", library="", enabled=True, **kwargs):
        name = str(library or "").strip()
        manifest = store.copy_manifest_for_runtime(name, enabled=bool(enabled)) if name else {}
        signature = store.content_signature(manifest, enabled=bool(enabled))
        return json.dumps({
            "storyboard": hashlib.sha256((storyboard_input or "").encode("utf-8")).hexdigest(),
            "gallery": signature,
        }, ensure_ascii=False, sort_keys=True)

    @classmethod
    def execute(cls, storyboard_input, library="", enabled=True) -> io.NodeOutput:
        name = str(library or "").strip()
        manifest = (store.copy_manifest_for_runtime(name, enabled=bool(enabled))
                    if name else {**store.empty_manifest_document(), "enabled": False})
        stats = {
            "total": len(manifest.get("cards") or ()),
            "available": len(store.enabled_cards(manifest)) if enabled else 0,
        }
        report = [
            "SPATIALDIRECTOR SHOT LIBRARY",
            "",
            f"Gallery: {name or '(not assigned yet — add an image in the gallery)'}",
            f"Switch: {'ON' if enabled else 'OFF'}",
            f"Revision: {manifest.get('revision', 0)} "
            f"(content {manifest.get('content_revision', 0)}, "
            f"analysis {manifest.get('analysis_revision', 0)})",
            f"Cards: {stats['total']} total, {stats['available']} active",
            f"Storage: {store.storage_root()}",
        ]
        if not name:
            report.append("Status: NO GALLERY ID. The gallery widget assigns one automatically.")
        elif not manifest.get("present"):
            report.append("Status: GALLERY FOLDER NOT PRESENT. Add an image to create it.")
        elif not enabled:
            report.append("Status: OFF — the gallery is excluded from directing.")
        elif not stats["available"]:
            report.append("Status: EMPTY — behaves exactly like OFF.")
        else:
            report.append("Status: ACTIVE — the Vision Director sends these photographs as images.")
        return io.NodeOutput(storyboard_input, json.dumps(manifest, ensure_ascii=False),
                             ui=ui.PreviewText("\n".join(report)))


class SpatialDirectorVisionDirector(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SpatialDirectorVisionDirector",
            display_name="SpatialDirector Vision Director",
            category=CATEGORY,
            description="Sends the storyboard, the spatial context, the optional visual "
                        "references and every active gallery photograph to an OpenAI-compatible "
                        "multimodal model. The director and keyframe instructions come only from "
                        "the two external SKILL inputs; this node contains no built-in prompt. "
                        "The returned image analysis is stored on the cards and removed from the "
                        "storyboard; [KEYFRAME BINDINGS] is left for the Keyframe Resolver.",
            inputs=[
                io.String.Input("system_prompt", display_name="SYSTEM PROMPT", multiline=True,
                                default="",
                                tooltip="External director SKILL. This is the system message; the "
                                        "node never adds artistic instructions to it."),
                io.String.Input("keyframe_skill", display_name="KEYFRAME SKILL", multiline=True,
                                default="",
                                tooltip="External keyframe analysis and selection SKILL. Attached "
                                        "after SYSTEM PROMPT only while the gallery is active."),
                io.String.Input("storyboard_input", display_name="STORYBOARD INPUT", multiline=True,
                                default="",
                                tooltip="The scenario and staging request."),
                io.String.Input("scene_json", display_name="SCENE JSON", multiline=True, default="",
                                tooltip="Structured scene description. Its character map "
                                        "(char_id -> name -> Picture) is passed as data."),
                io.String.Input("shot_library_json", display_name="SHOT LIBRARY JSON", multiline=True,
                                default="",
                                tooltip="SHOT_LIBRARY_JSON from SpatialDirector Shot Library. "
                                        "Controls the shared ON/OFF switch and the photographs."),
                *[io.Image.Input(f"image_{index}", optional=True,
                                 tooltip=f"Optional visual reference <Picture {index}>.")
                  for index in range(1, 10)],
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
                                        "manifest, logs or exported data."),
                io.Float.Input("temperature", default=0.7, min=0.0, max=2.0, step=0.05,
                               display_name="TEMPERATURE"),
                io.Float.Input("top_p", default=0.95, min=0.0, max=1.0, step=0.01,
                               display_name="TOP P"),
                io.Int.Input("top_k", default=0, min=0, max=1000, step=1, display_name="TOP K",
                             tooltip="Sent only to OpenAI-compatible/local servers; 0 omits it."),
                io.Int.Input("max_tokens", default=8192, min=1, max=131072, step=1,
                             display_name="MAX TOKENS"),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, step=1,
                             display_name="SEED"),
                io.Combo.Input("thinking", options=list(vision_director.THINKING_MODES),
                               default="AUTO", display_name="THINKING",
                               tooltip="AUTO sends no thinking flag. ON/OFF are sent only to the "
                                       "DeepSeek dialect and dropped automatically if refused."),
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
            ],
            outputs=[
                io.String.Output(display_name="STORYBOARD_RESULT",
                                 tooltip="The director's answer without [KEYFRAME ANALYSIS]. "
                                         "[KEYFRAME BINDINGS] is left for the Resolver."),
                io.String.Output(display_name="SHOT_LIBRARY_JSON",
                                 tooltip="The gallery snapshot after analysis was stored."),
                io.String.Output(display_name="DIAGNOSTICS"),
                io.String.Output(display_name="RAW_RESPONSE",
                                 tooltip="The model answer exactly as received."),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, system_prompt="", keyframe_skill="", storyboard_input="",
                           scene_json="", shot_library_json="", provider="DeepSeek",
                           base_url="", model="", api_key="", temperature=0.7, top_p=0.95,
                           top_k=0, max_tokens=8192, seed=0, thinking="AUTO", timeout=180,
                           image_analysis_size="1024 px", image_quality=90, max_request_mb=0.0,
                           **kwargs):
        images = [_tensor_digest(kwargs.get(f"image_{index}")) for index in range(1, 10)]
        manifest, _note = store.read_manifest_json(shot_library_json)
        signature = store.content_signature(manifest)
        library_id = str(manifest.get("library_id") or "").strip()
        if library_id:
            # The gallery can change through HTTP while this connection holds an older string.
            try:
                signature["disk"] = store.content_signature(
                    store.copy_manifest_for_runtime(library_id))
            except store.LibraryError:
                pass
        return json.dumps({
            "gallery": signature,
            "images": images,
            "texts": [hashlib.sha256((value or "").encode("utf-8")).hexdigest()
                      for value in (system_prompt, keyframe_skill, storyboard_input, scene_json)],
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
    def execute(cls, system_prompt, keyframe_skill, storyboard_input, scene_json,
                shot_library_json, provider="DeepSeek", base_url="", model="", api_key="",
                temperature=0.7, top_p=0.95, top_k=0, max_tokens=8192, seed=0, thinking="AUTO",
                timeout=180, image_analysis_size="1024 px", image_quality=90,
                max_request_mb=0.0, **kwargs) -> io.NodeOutput:
        images = [kwargs.get(f"image_{index}") for index in range(1, 10)]
        try:
            result = vision_director.direct(
                system_prompt=system_prompt,
                keyframe_skill=keyframe_skill,
                storyboard_input=storyboard_input,
                scene_json=scene_json,
                shot_library_json=shot_library_json,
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
            raise ValueError(f"SpatialDirector Vision Director: {error}") from error
        return io.NodeOutput(result.storyboard_result, result.shot_library_json,
                             result.diagnostics, result.raw_response,
                             ui=ui.PreviewText(result.diagnostics))


class SpatialDirectorKeyframeResolver(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SpatialDirectorKeyframeResolver",
            display_name="SpatialDirector Keyframe Resolver",
            category=CATEGORY,
            description="Extracts [KEYFRAME BINDINGS] from the storyboarder's answer, validates the "
                        "card ids against the gallery snapshot and the shot ids against "
                        "[CAMERA JSON], and removes the service block even when the subsystem is "
                        "OFF so it never reaches the prompt or MiniMax H3.",
            inputs=[
                io.String.Input("storyboard_result", display_name="STORYBOARD_RESULT", multiline=True,
                                default="",
                                tooltip="The storyboarder's full answer: the artistic prompt, "
                                        "[CAMERA JSON] and the optional [KEYFRAME BINDINGS] block."),
                io.String.Input("shot_library_json", display_name="SHOT_LIBRARY_JSON", multiline=True,
                                default="",
                                tooltip="SHOT_LIBRARY_JSON from SpatialDirector Vision Director or "
                                        "Shot Library."),
                io.Boolean.Input("enabled", display_name="ENABLED", default=True,
                                 label_on="ON", label_off="OFF",
                                 tooltip="OFF removes the service block and emits empty bindings."),
            ],
            outputs=[
                io.String.Output(display_name="CLEAN_STORYBOARD_RESULT",
                                 tooltip="The storyboard without the service block, ready for "
                                         "SpatialDirector Render."),
                io.String.Output(display_name="KEYFRAME_BINDINGS",
                                 tooltip="Validated spatialdirector.keyframe_bindings/1 document "
                                         "with the stable card UUID and image sha256."),
                io.String.Output(display_name="DIAGNOSTICS"),
            ],
        )

    @classmethod
    def execute(cls, storyboard_result, shot_library_json="", enabled=True) -> io.NodeOutput:
        resolved = resolve(storyboard_result, shot_library_json, enabled)
        return io.NodeOutput(resolved.clean_storyboard, resolved.bindings_json,
                             resolved.diagnostics)


class SpatialDirectorCinematicKeyframeControl(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SpatialDirectorCinematicKeyframeControl",
            display_name="SpatialDirector Cinematic Keyframe Control",
            category=CATEGORY,
            description="Attaches the selected artistic images to an existing MiniMax H3 "
                        "conditioning as native keyframe guides. The frame index of every guide is "
                        "the shot's real frame_start from DEBUG_DATA. Existing references, audio "
                        "conditioning, the AV latent and any already attached guide are preserved.",
            inputs=[
                io.Conditioning.Input("positive"),
                io.Latent.Input("latent", tooltip="The AV latent from the same MiniMax H3 "
                                                  "conditioning node."),
                io.Vae.Input("vae", tooltip="MiniMax H3 video VAE used to encode the guides."),
                io.String.Input("shot_library_json", display_name="SHOT_LIBRARY_JSON", multiline=True,
                                default="",
                                tooltip="SHOT_LIBRARY_JSON from SpatialDirector Shot Library."),
                io.String.Input("keyframe_bindings", display_name="KEYFRAME_BINDINGS", multiline=True,
                                default="",
                                tooltip="KEYFRAME_BINDINGS from SpatialDirector Keyframe Resolver."),
                io.String.Input("debug_data", display_name="DEBUG_DATA", multiline=True, default="",
                                tooltip="DEBUG_DATA from the SpatialDirector Render that computed "
                                        "this take."),
                io.String.Input("spatial_facts_json", display_name="SPATIAL_FACTS_JSON", optional=True,
                                multiline=True, default="",
                                tooltip="Optional SPATIAL_FACTS_JSON from the same Render for the "
                                        "structured spatial check. Without it the check reports "
                                        "UNVERIFIED."),
                io.Boolean.Input("enabled", display_name="ENABLED", default=True,
                                 label_on="ON", label_off="OFF",
                                 tooltip="OFF returns the conditioning unchanged."),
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
    def execute(cls, positive, latent, vae, shot_library_json="", keyframe_bindings="",
                debug_data="", spatial_facts_json="", enabled=True) -> io.NodeOutput:
        manifest, library_note = store.read_manifest_json(shot_library_json)
        gallery_enabled = manifest.get("enabled", True) is not False
        if not enabled or not gallery_enabled:
            document = _timeline(manifest, [], enabled=False)
            text = (_disabled_report() if not enabled else
                    "\n".join([CONTROL_HEADER, "", "Status: DISABLED BY THE SHOT LIBRARY",
                               "CINEMATIC KEYFRAMES is OFF: the conditioning is returned "
                               "unchanged."]))
            return io.NodeOutput(positive, json.dumps(document, ensure_ascii=False, indent=2), text)

        try:
            bindings = load_bindings(keyframe_bindings)
        except KeyframeContractError as error:
            document = _timeline(manifest, [], enabled=True, notes=[str(error)])
            return io.NodeOutput(positive, json.dumps(document, ensure_ascii=False, indent=2),
                                 "\n".join([CONTROL_HEADER, "", "Status: ERROR",
                                            str(error),
                                            "The conditioning is returned unchanged."]))

        positive, document, text = run_keyframe_control(
            positive, latent, vae, manifest, bindings, debug_data, spatial_facts_json,
            enabled=True, library_note=library_note)
        if not bindings.bindings:
            return io.NodeOutput(positive, json.dumps(document, ensure_ascii=False, indent=2), text)
        return io.NodeOutput(positive, json.dumps(document, ensure_ascii=False, indent=2), text,
                             ui=ui.PreviewText(text))


def run_keyframe_control(positive, latent, vae, manifest, bindings, debug_data="",
                         spatial_facts_json="", enabled=True, *, library_note="",
                         include_take=False):
    """Shared executor of the legacy and V2 Keyframe Control nodes.

    ``manifest`` is the runtime gallery manifest, ``bindings`` a :class:`BindingDocument`.
    Returns ``(positive, timeline_document, diagnostics_text)``. The stock H3 guide node,
    ``validate()`` and ``h3_adapter`` are called unchanged.
    """
    from . import h3_adapter

    manifest = manifest if isinstance(manifest, dict) else {}
    gallery_enabled = manifest.get("enabled", True) is not False
    if not enabled or not gallery_enabled:
        document = _timeline(manifest, [], enabled=False)
        text = (_disabled_report() if not enabled else
                "\n".join([CONTROL_HEADER, "", "Status: DISABLED BY THE SHOT LIBRARY",
                           "CINEMATIC KEYFRAMES is OFF: the conditioning is returned "
                           "unchanged."]))
        return positive, document, text

    if not bindings.bindings:
        notes = [library_note] if library_note else []
        document = _timeline(manifest, [], enabled=True, notes=notes)
        text = "\n".join([CONTROL_HEADER, "", "Status: NO BINDINGS",
                          "The director selected no cinematic keyframe.",
                          "The conditioning is returned unchanged."]
                         + [f"Note: {note}" for note in notes])
        return positive, document, text

    try:
        size = h3_adapter.latent_size(latent)
    except h3_adapter.GuideError as error:
        raise ValueError(f"SpatialDirector Cinematic Keyframe Control: {error}") from error

    before = h3_adapter.conditioning_signature(positive)
    notes = [library_note] if library_note else []
    validation = validate(bindings.bindings, manifest, debug_data, spatial_facts_json,
                          h3_frame_count=size["frames"])
    library_name = store.resolve_library_name(manifest.get("library_id"))
    positive, applied, attach_notes = h3_adapter.attach_guides(
        positive, latent, vae, validation.plans, library_name=library_name)
    notes.extend(attach_notes)
    if bindings.storyboard_sha256:
        notes.append(f"Bindings were parsed from storyboard sha256 "
                     f"{bindings.storyboard_sha256[:16]}\u2026")
    if (bindings.library_revision
            and manifest.get("revision") not in (None, bindings.library_revision)):
        notes.append(f"The library revision changed from {bindings.library_revision} to "
                     f"{manifest.get('revision')} after the storyboard was parsed; cards were "
                     f"resolved by their stable id.")
    if (bindings.library_content_revision
            and manifest.get("content_revision") not in (None, bindings.library_content_revision)):
        notes.append(f"The gallery content revision changed from "
                     f"{bindings.library_content_revision} to "
                     f"{manifest.get('content_revision')} after the storyboard was parsed; "
                     f"cards were resolved by their stable UUID and verified sha256.")

    preservation = h3_adapter.preservation(positive, before)
    take = None
    if include_take:
        take_info = validation.take or {}
        fps = take_info.get("fps")
        frame_count = take_info.get("frame_count")
        duration = None
        if isinstance(fps, (int, float)) and not isinstance(fps, bool) and fps > 0 \
                and isinstance(frame_count, (int, float)) and not isinstance(frame_count, bool):
            duration = float(frame_count) / float(fps)
        take = {"fps": fps, "frame_count": frame_count, "duration_s": duration}
    document = _timeline(manifest, validation.plans, enabled=True, applied=applied,
                         h3=size, notes=notes,
                         library_revision=bindings.library_revision,
                         storyboard_sha256=bindings.storyboard_sha256,
                         preservation=preservation, take=take)
    text = validation_report(validation, library=manifest,
                             available=len(store.enabled_cards(manifest)),
                             selected=len(bindings.bindings), preservation=preservation,
                             extra_notes=notes)
    return positive, document, text


def _disabled_report() -> str:
    return "\n".join([CONTROL_HEADER, "", "Status: DISABLED",
                      "The subsystem is OFF: the conditioning is returned unchanged."])


def _timeline(manifest, plans, *, enabled, applied=None, h3=None, notes=(),
              library_revision=0, storyboard_sha256="", preservation=None, take=None) -> dict:
    cards = store.enabled_cards(manifest)
    guides = [plan.as_dict() for plan in plans]
    counts = {}
    for plan in plans:
        counts[plan.status] = counts.get(plan.status, 0) + 1
    document = timeline_document(
        enabled=bool(enabled),
        library_id=str((manifest or {}).get("library_id") or ""),
        library_revision=int((manifest or {}).get("revision") or 0),
        library_content_revision=int((manifest or {}).get("content_revision") or 0),
        bindings_library_revision=int(library_revision or 0),
        storyboard_sha256=str(storyboard_sha256 or ""),
        available_cards=len(cards),
        selected_cards=len(plans),
        applied_guides=len(applied or []),
        rejected_guides=len([plan for plan in plans if not plan.applies]),
        statuses=counts,
        h3=h3 or {},
        preservation=preservation or {},
        guides=guides,
        notes=list(notes),
    )
    if take is not None:
        document["take"] = take
    return document
