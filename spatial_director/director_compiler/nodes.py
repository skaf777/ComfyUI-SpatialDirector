"""ComfyUI nodes for the Director Compiler.

SpatialDirector Director Input   (RCS + facts -> request + protected packet)
SpatialDirector Director Compiler (packet + DeepSeek response -> H3 prompt)

Neither node calls a language model.
"""
from __future__ import annotations

import hashlib
import json

from comfy_api.latest import io

from . import (DIAGNOSTICS_SCHEMA, HEADINGS, DirectorError, assemble_h3, assembly_trace,
               build_packet, dump_packet, load_packet, protected_fragments,
               validate_performance, verify_protected)
from .contracts import canonical_json

CATEGORY = "SpatialDirector"


class SpatialDirectorDirectorInput(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SpatialDirectorDirectorInput",
            display_name="SpatialDirector Director Input",
            category=CATEGORY,
            description="Resolves the already calculated RCS and SPATIAL_FACTS_JSON into a "
                        "protected DIRECTOR_PACKET and the DIRECTOR_REQUEST for the existing "
                        "DeepSeek node. It never calls a model and never re-renders the scene.",
            inputs=[
                io.String.Input("resolved_cinematic_scene", display_name="RESOLVED_CINEMATIC_SCENE",
                                multiline=True, default="",
                                tooltip="RESOLVED_CINEMATIC_SCENE from SpatialDirector Render."),
                io.String.Input("spatial_facts_json", display_name="SPATIAL_FACTS_JSON",
                                multiline=True, default="",
                                tooltip="SPATIAL_FACTS_JSON from the same SpatialDirector Render."),
            ],
            outputs=[
                io.String.Output(display_name="DIRECTOR_REQUEST",
                                 tooltip="Request JSON for the existing DeepSeek node. The performance "
                                         "SKILL is supplied separately and is not included."),
                io.String.Output(display_name="DIRECTOR_PACKET",
                                 tooltip="Frozen protected spatial package with its SHA-256."),
            ],
        )

    @classmethod
    def execute(cls, resolved_cinematic_scene, spatial_facts_json) -> io.NodeOutput:
        try:
            packet, request = build_packet(resolved_cinematic_scene, spatial_facts_json)
        except DirectorError as exc:
            raise DirectorError(f'SpatialDirector Director Input: {exc}') from exc
        return io.NodeOutput(request, dump_packet(packet))


def _stats(packet):
    return {key: value for key, value in packet.stats}


def _diagnostics(packet, performance, prompt, response_text):
    fragments = protected_fragments(packet)
    failures = verify_protected(packet, prompt, performance)
    lengths = _stats(packet)
    lengths.update({
        'director_response_characters': len(response_text),
        'h3_prompt_characters': len(prompt),
        'h3_prompt_words': len(prompt.split()),
    })
    heading_rows = []
    for heading in HEADINGS:
        index = prompt.find(f'{heading}:\n')
        heading_rows.append({'field': heading, 'present': index >= 0,
                             'position': index})
    return {
        'schema': DIAGNOSTICS_SCHEMA,
        'status': 'OK' if not failures else 'FAIL',
        'packet_id': hashlib.sha256(canonical_json(packet.to_json()).encode('utf-8')).hexdigest(),
        'shots': len(packet.shots),
        'performance_events': len(performance.events),
        'speech_events': len(packet.speech),
        'protected': {
            'sha256': hashlib.sha256(canonical_json(fragments).encode('utf-8')).hexdigest(),
            'fragments': len(fragments),
            'verified': not failures,
            'failures': list(failures),
        },
        'lengths': lengths,
        'headings': heading_rows,
        'unresolved': list(performance.unresolved),
        'diagnostics': list(packet.diagnostics) + list(performance.diagnostics),
        'trace': assembly_trace(packet, performance),
    }


class SpatialDirectorDirectorCompiler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SpatialDirectorDirectorCompiler",
            display_name="SpatialDirector Director Compiler",
            category=CATEGORY,
            description="Verifies the protected director packet and the DeepSeek performance "
                        "answer, then assembles the six-field MiniMax H3 prompt with the spatial "
                        "block inserted verbatim. It never calls a model.",
            inputs=[
                io.String.Input("director_packet", display_name="DIRECTOR_PACKET", multiline=True,
                                default="",
                                tooltip="DIRECTOR_PACKET from SpatialDirector Director Input."),
                io.String.Input("director_response", display_name="DIRECTOR_RESPONSE",
                                multiline=True, default="",
                                tooltip="The DeepSeek answer to DIRECTOR_REQUEST."),
            ],
            outputs=[
                io.String.Output(display_name="H3_PROMPT",
                                 tooltip="Six-field MiniMax H3 prompt with the protected spatial "
                                         "block inserted verbatim."),
                io.String.Output(display_name="DIAGNOSTICS",
                                 tooltip="Integrity, coverage, length statistics and trace. Never "
                                         "part of H3_PROMPT."),
            ],
        )

    @classmethod
    def execute(cls, director_packet, director_response) -> io.NodeOutput:
        try:
            packet, _ = load_packet(director_packet)
            performance = validate_performance(director_response, packet)
            prompt = assemble_h3(packet, performance)
        except DirectorError as exc:
            raise DirectorError(f'SpatialDirector Director Compiler: {exc}') from exc
        report = _diagnostics(packet, performance, prompt, director_response)
        return io.NodeOutput(prompt, json.dumps(report, ensure_ascii=False, indent=2))
