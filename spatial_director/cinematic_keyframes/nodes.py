"""The three SpatialDirector Cinematic Keyframes nodes.

SpatialDirector Shot Library                 (STORYBOARD_INPUT -> catalog + manifest)
SpatialDirector Keyframe Resolver            (storyboard result -> clean result + bindings)
SpatialDirector Cinematic Keyframe Control   (bindings + DEBUG_DATA -> native H3 guides)

None of them renders, re-projects, re-times or re-solves a camera. The shot boundaries come
from the ``frame_start`` values SpatialDirector Render already wrote into ``DEBUG_DATA``.
"""

from __future__ import annotations

import json

from comfy_api.latest import io, ui

from . import library as store
from .catalog import append_catalog, catalog_text, catalog_stats
from .contracts import KeyframeContractError, load_bindings, timeline_document
from .resolver import resolve
from .validator import report as validation_report
from .validator import validate

CATEGORY = "SpatialDirector"

CONTROL_HEADER = "SPATIALDIRECTOR CINEMATIC KEYFRAMES"


class SpatialDirectorShotLibrary(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SpatialDirectorShotLibrary",
            display_name="SpatialDirector Shot Library",
            category=CATEGORY,
            description="Keeps a library of authored cinematic images for one scene and appends "
                        "their compact catalog to the storyboard request. The director sees stable "
                        "card codes and descriptions, never images or file paths. The library is "
                        "stored under ComfyUI/input and survives restarts and node updates.",
            inputs=[
                io.String.Input("storyboard_input", display_name="STORYBOARD_INPUT", multiline=True,
                                default="",
                                tooltip="STORYBOARD_INPUT from SpatialDirector Packet."),
                io.String.Input("library", display_name="LIBRARY", default="",
                                tooltip="Shot library name, e.g. LAB03. Use SELECT LIBRARY in the gallery."),
                io.Boolean.Input("enabled", display_name="ENABLED", default=True,
                                 label_on="ON", label_off="OFF",
                                 tooltip="OFF passes STORYBOARD_INPUT through unchanged."),
            ],
            outputs=[
                io.String.Output(display_name="STORYBOARD_INPUT",
                                 tooltip="The original request plus [AVAILABLE CINEMATIC KEYFRAMES]."),
                io.String.Output(display_name="SHOT_LIBRARY_JSON",
                                 tooltip="The runtime manifest of the selected library."),
            ],
        )

    @classmethod
    def execute(cls, storyboard_input, library="", enabled=True) -> io.NodeOutput:
        name = str(library or "").strip()
        if name:
            try:
                loaded = store.load_manifest(name)
            except store.LibraryError as error:
                raise ValueError(f"SpatialDirector Shot Library: {error}") from error
            manifest = ({**loaded, "present": True} if loaded is not None
                        else store.empty_manifest_document(name))
        else:
            manifest = store.empty_manifest_document()
        stats = catalog_stats(manifest)
        report = [
            "SPATIALDIRECTOR SHOT LIBRARY",
            "",
            f"Library: {name or '(none selected)'}",
            f"Revision: {stats['revision']}",
            f"Cards: {stats['total']} total, {stats['available']} enabled",
            f"Storage: {store.storage_root()}",
        ]
        if not enabled:
            report.append("Status: DISABLED \u2014 STORYBOARD_INPUT is returned unchanged.")
            return io.NodeOutput(storyboard_input, json.dumps(manifest, ensure_ascii=False),
                                 ui=ui.PreviewText("\n".join(report)))
        if not name:
            report.append("Status: NO LIBRARY \u2014 select or create a library in the gallery.")
            return io.NodeOutput(storyboard_input, json.dumps(manifest, ensure_ascii=False),
                                 ui=ui.PreviewText("\n".join(report)))
        if not manifest.get("present"):
            raise ValueError(f"SpatialDirector Shot Library: shot library {name!r} does not exist. "
                             f"Create it in the node gallery or select an existing library.")
        catalog = catalog_text(manifest)
        report.append(f"Status: {'CATALOG APPENDED' if catalog else 'NO ENABLED CARDS'}")
        if catalog:
            report.append(f"Catalog: {stats['available']} cards, {len(catalog)} characters")
        else:
            report.append("Every card is disabled, so STORYBOARD_INPUT is returned unchanged.")
        return io.NodeOutput(append_catalog(storyboard_input, catalog),
                             json.dumps(manifest, ensure_ascii=False),
                             ui=ui.PreviewText("\n".join(report)))


class SpatialDirectorKeyframeResolver(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SpatialDirectorKeyframeResolver",
            display_name="SpatialDirector Keyframe Resolver",
            category=CATEGORY,
            description="Extracts [KEYFRAME BINDINGS] from the storyboarder's answer, validates the "
                        "card ids against the library and the shot ids against [CAMERA JSON], and "
                        "removes the service block so it never reaches the prompt or MiniMax H3.",
            inputs=[
                io.String.Input("storyboard_result", display_name="STORYBOARD_RESULT", multiline=True,
                                default="",
                                tooltip="The storyboarder's full answer: the artistic prompt, "
                                        "[CAMERA JSON] and the optional [KEYFRAME BINDINGS] block."),
                io.String.Input("shot_library_json", display_name="SHOT_LIBRARY_JSON", multiline=True,
                                default="",
                                tooltip="SHOT_LIBRARY_JSON from SpatialDirector Shot Library."),
                io.Boolean.Input("enabled", display_name="ENABLED", default=True,
                                 label_on="ON", label_off="OFF",
                                 tooltip="OFF returns STORYBOARD_RESULT unchanged and empty bindings."),
            ],
            outputs=[
                io.String.Output(display_name="CLEAN_STORYBOARD_RESULT",
                                 tooltip="The storyboard without the service block, ready for "
                                         "SpatialDirector Render."),
                io.String.Output(display_name="KEYFRAME_BINDINGS",
                                 tooltip="Validated spatialdirector.keyframe_bindings/1 document."),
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
        from . import h3_adapter

        manifest, library_note = store.read_manifest_json(shot_library_json)
        if not enabled:
            document = _timeline(manifest, [], enabled=False)
            return io.NodeOutput(positive, json.dumps(document, ensure_ascii=False, indent=2),
                                 _disabled_report())

        try:
            bindings = load_bindings(keyframe_bindings)
        except KeyframeContractError as error:
            document = _timeline(manifest, [], enabled=True, notes=[str(error)])
            return io.NodeOutput(positive, json.dumps(document, ensure_ascii=False, indent=2),
                                 "\n".join([CONTROL_HEADER, "", "Status: ERROR",
                                            str(error),
                                            "The conditioning is returned unchanged."]))

        if not bindings.bindings:
            notes = [library_note] if library_note else []
            document = _timeline(manifest, [], enabled=True, notes=notes)
            return io.NodeOutput(positive, json.dumps(document, ensure_ascii=False, indent=2),
                                 "\n".join([CONTROL_HEADER, "", "Status: NO BINDINGS",
                                            "The director selected no cinematic keyframe.",
                                            "The conditioning is returned unchanged."]
                                           + [f"Note: {note}" for note in notes]))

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
        if bindings.library_revision and manifest.get("revision") not in (None, bindings.library_revision):
            notes.append(f"The library revision changed from {bindings.library_revision} to "
                         f"{manifest.get('revision')} after the storyboard was parsed; cards were "
                         f"resolved by their stable id.")

        preservation = h3_adapter.preservation(positive, before)
        document = _timeline(manifest, validation.plans, enabled=True, applied=applied,
                            h3=size, notes=notes,
                            library_revision=bindings.library_revision,
                            storyboard_sha256=bindings.storyboard_sha256,
                            preservation=preservation)
        text = validation_report(validation, library=manifest,
                                 available=len(store.enabled_cards(manifest)),
                                 selected=len(bindings.bindings), preservation=preservation,
                                 extra_notes=notes)
        return io.NodeOutput(positive, json.dumps(document, ensure_ascii=False, indent=2), text,
                             ui=ui.PreviewText(text))


def _disabled_report() -> str:
    return "\n".join([CONTROL_HEADER, "", "Status: DISABLED",
                      "The subsystem is OFF: the conditioning is returned unchanged."])


def _timeline(manifest, plans, *, enabled, applied=None, h3=None, notes=(),
              library_revision=0, storyboard_sha256="", preservation=None) -> dict:
    cards = store.enabled_cards(manifest)
    guides = [plan.as_dict() for plan in plans]
    counts = {}
    for plan in plans:
        counts[plan.status] = counts.get(plan.status, 0) + 1
    return timeline_document(
        enabled=bool(enabled),
        library_id=str((manifest or {}).get("library_id") or ""),
        library_revision=int((manifest or {}).get("revision") or 0),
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
