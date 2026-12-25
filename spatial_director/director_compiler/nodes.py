"""ComfyUI nodes for the Director Compiler.

SpatialDirector Director Input   (RCS + facts -> request + protected packet)
SpatialDirector Director Compiler (packet + DeepSeek response -> H3 prompt)

Neither node calls a language model.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import time

from comfy_api.latest import io

from . import (DIAGNOSTICS_SCHEMA, HEADINGS, PLACEHOLDER_DIAGNOSTICS_SCHEMA, DirectorError,
               assemble_h3, assembly_trace, build_packet, build_placeholder_packet,
               build_semantic_packet, coverage_report, dump_packet, dump_protected_packet,
               dump_semantic_packet, expand_placeholders, finalize_h3_prompt, load_packet,
               load_protected_packet, load_semantic_packet, looks_like_final_prompt,
               looks_like_protected_packet, looks_like_semantic_packet, packet_trace,
               parse_placeholder_draft, placeholder_packet_id, prompt_context,
               protected_fragments, semantic_diagnostics, validate_expanded_prompt,
               validate_performance, validate_placeholder_usage, verify_protected)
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
                io.Combo.Input("mode", display_name="MODE",
                               options=["DIRECTOR PERFORMANCE", "PROTECTED PLACEHOLDERS",
                                        "SEMANTIC CONTRACT"],
                               default="DIRECTOR PERFORMANCE",
                               tooltip="DIRECTOR PERFORMANCE keeps the published request and "
                                       "packet. PROTECTED PLACEHOLDERS instead builds canonical "
                                       "protected fragments and asks for a draft that only "
                                       "places their tokens. SEMANTIC CONTRACT sends the RCS "
                                       "once plus a compact set of addressable obligations."),
                io.String.Input("resolved_cinematic_scene", display_name="RESOLVED_CINEMATIC_SCENE",
                                multiline=True, default="",
                                tooltip="RESOLVED_CINEMATIC_SCENE from SpatialDirector Render."),
                io.String.Input("spatial_facts_json", display_name="SPATIAL_FACTS_JSON",
                                multiline=True, default="",
                                tooltip="SPATIAL_FACTS_JSON from the same SpatialDirector Render."),
                io.String.Input('reference_transport', display_name='REFERENCE TRANSPORT',
                                optional=True, multiline=True, default='',
                                tooltip='SEMANTIC CONTRACT only. Actual declared ordinals, not media: '
                                        '{"previs":1,"audio":[]}. Blank = unknown; 0 = no previs.'),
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
    def execute(cls, resolved_cinematic_scene, spatial_facts_json,
                mode="DIRECTOR PERFORMANCE", reference_transport="") -> io.NodeOutput:
        selected = str(mode or '').strip().upper()
        try:
            if selected in ('PROTECTED PLACEHOLDERS', 'PROTECTED_PLACEHOLDERS'):
                packet, request = build_placeholder_packet(resolved_cinematic_scene,
                                                           spatial_facts_json)
                return io.NodeOutput(request, dump_protected_packet(packet))
            if selected in ('SEMANTIC CONTRACT', 'SEMANTIC_CONTRACT'):
                contract, request = build_semantic_packet(resolved_cinematic_scene,
                                                          spatial_facts_json,
                                                          reference_transport=reference_transport)
                return io.NodeOutput(request, dump_semantic_packet(contract))
            packet, request = build_packet(resolved_cinematic_scene, spatial_facts_json)
        except DirectorError as exc:
            raise DirectorError(f'SpatialDirector Director Input: {exc}') from exc
        return io.NodeOutput(request, dump_packet(packet))


def _final_gate_capture(prompt, packet, stage='COMPILER'):
    """Save the gate input and its speech parsing before a possible exception.

    The file is written before ``finalize_h3_prompt`` is called, so it exists
    even when the gate raises.  It lives under the system temp folder, never in
    the prompt and never in the output.  The last 20 captures are kept.
    """
    try:
        from .final_validation import diagnose_speech
        root = Path(tempfile.gettempdir()) / 'spatialdirector_final_gate'
        root.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime('%Y%m%d-%H%M%S')
        digest = hashlib.sha256((prompt or '').encode('utf-8')).hexdigest()[:12]
        stage = 'CORRECTOR' if stage == 'CORRECTOR' else 'COMPILER'
        path = root / f'{stamp}_{time.time_ns()}_{stage}_{digest}.txt'
        body = '[PROMPT]\n' + (prompt or '') + '\n\n' + diagnose_speech(prompt, packet)
        path.write_text(body, encoding='utf-8')
        for old in sorted(root.glob('*.txt'))[:-20]:
            try:
                old.unlink()
                old.with_suffix('.result.json').unlink(missing_ok=True)
            except OSError:
                pass
        return path
    except Exception:
        return None


def _delivery_capture(capture, report, prompt=None):
    if capture is None:
        return
    try:
        capture.with_suffix('.result.json').write_text(json.dumps({
            'diagnostics': report, 'h3_prompt': prompt}, ensure_ascii=False, indent=2), encoding='utf-8')
    except OSError as exc:
        print('[SpatialDirector] DIAGNOSTICS_WRITE_FAILED:', exc)


def _stats(packet):
    return {key: value for key, value in packet.stats}


def _final_gate_diagnostics(packet, prompt, gate, response_text, *, mode, extra=None):
    """Shared report shape for a prompt that passed the final validation gate."""
    lengths = {
        'director_response_characters': len(response_text or ''),
        'h3_prompt_characters': len(prompt),
        'h3_prompt_words': len(prompt.split()),
    }
    report = {
        'schema': DIAGNOSTICS_SCHEMA,
        'mode': mode,
        'status': 'OK',
        'packet_id': hashlib.sha256(canonical_json(packet.to_json()).encode('utf-8')).hexdigest(),
        'shots': len(getattr(packet, 'shots', ())),
        'speech_events': len(getattr(packet, 'speech', ())),
        'final_gate': gate.to_json(),
        'identity_normalization': gate.identity_normalization or gate.to_json().get(
            'identity_normalization'),
        'lengths': lengths,
        'headings': [{'field': heading, 'present': f'{heading}:' in prompt,
                      'position': prompt.find(f'{heading}:')}
                     for heading in HEADINGS],
        'diagnostics': list(getattr(packet, 'diagnostics', ())),
    }
    if extra:
        report.update(extra)
    return report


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


def _placeholder_diagnostics(packet, draft, prompt, response_text, recovered, failures):
    lengths = {
        'director_response_characters': len(response_text),
        'h3_prompt_characters': len(prompt),
        'h3_prompt_words': len(prompt.split()),
        'subject_definitions_characters': len(packet.subject_definitions),
    }
    heading_rows = []
    for heading in HEADINGS:
        index = prompt.find(f'{heading}:\n')
        heading_rows.append({'field': heading, 'present': index >= 0, 'position': index})
    coverage = coverage_report(packet)
    return {
        'schema': PLACEHOLDER_DIAGNOSTICS_SCHEMA,
        'mode': 'PROTECTED PLACEHOLDERS',
        'status': 'OK' if not failures else 'FAIL',
        'packet_id': placeholder_packet_id(packet),
        'packet_version': packet.version,
        'rcs_version': packet.rcs_version,
        'shots': len(packet.shots),
        'speech_events': len(packet.speech),
        'protected': {
            'fragments': len(packet.fragments),
            'required': len(packet.required_tokens()),
            'recovered': list(recovered),
            'verified': not failures,
            'failures': list(failures),
            'validation': {
                'packet_id_matches': draft.packet_id == placeholder_packet_id(packet),
                'tokens_placed_once': not failures,
                'no_unknown_tokens': not failures,
                'speech_once': not failures,
            },
        },
        'coverage': coverage,
        'lengths': lengths,
        'headings': heading_rows,
        'limitations': list(packet.limitations),
        'diagnostics': list(packet.diagnostics),
        'trace': packet_trace(packet),
    }


class SpatialDirectorDirectorCompiler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SpatialDirectorDirectorCompiler",
            display_name="SpatialDirector Director Compiler",
            category=CATEGORY,
            description="Verifies the protected director packet and the DeepSeek answer. A "
                        "finished six-field prompt passes through the deterministic final "
                        "validation gate; a structured performance answer keeps the existing "
                        "programmatic assembly. It never calls a model.",
            inputs=[
                io.String.Input("director_packet", display_name="DIRECTOR_PACKET", multiline=True,
                                default="",
                                tooltip="DIRECTOR_PACKET from SpatialDirector Director Input."),
                io.String.Input("director_response", display_name="DIRECTOR_RESPONSE",
                                multiline=True, default="",
                                tooltip="The DeepSeek answer to DIRECTOR_REQUEST."),
                io.Combo.Input('validation_stage', display_name='VALIDATION STAGE',
                               options=['COMPILER', 'CORRECTOR'], default='CORRECTOR',
                               tooltip='Label this existing instance for diagnostics; no new generation step.'),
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
    def execute(cls, director_packet, director_response, validation_stage='CORRECTOR') -> io.NodeOutput:
        if looks_like_protected_packet(director_packet):
            return cls._execute_placeholders(director_packet, director_response)
        if looks_like_semantic_packet(director_packet):
            return cls._execute_semantic(director_packet, director_response, validation_stage)
        try:
            packet, _ = load_packet(director_packet)
            if looks_like_final_prompt(director_response):
                # The Corrector returned the finished prompt instead of the structured answer:
                # protect the formal H3 syntax and the speech contract, then stop.
                from .delivery_guard import restore_packet_picture_bindings
                director_response = restore_packet_picture_bindings(director_response, packet.picture_delivery)
                capture = _final_gate_capture(director_response, packet)
                try:
                    prompt, gate = finalize_h3_prompt(director_response, packet)
                except DirectorError as exc:
                    raise DirectorError(
                        str(exc) + (f' [gate diagnostics: {capture}]' if capture else '')
                    ) from exc
                report = _final_gate_diagnostics(packet, prompt, gate, director_response,
                                                 mode='FINAL PROMPT')
                return io.NodeOutput(prompt, json.dumps(report, ensure_ascii=False, indent=2))
            performance = validate_performance(director_response, packet)
            prompt = assemble_h3(packet, performance)
        except DirectorError as exc:
            raise DirectorError(f'SpatialDirector Director Compiler: {exc}') from exc
        report = _diagnostics(packet, performance, prompt, director_response)
        return io.NodeOutput(prompt, json.dumps(report, ensure_ascii=False, indent=2))

    @classmethod
    def _execute_placeholders(cls, director_packet, director_response) -> io.NodeOutput:
        """The protected-placeholder path. The old performance path above is unchanged."""
        try:
            packet, _ = load_protected_packet(director_packet)
            draft = parse_placeholder_draft(director_response)
            recovered = validate_placeholder_usage(packet, draft)
            prompt, notes = expand_placeholders(packet, draft, recovered)
            failures = validate_expanded_prompt(packet, prompt)
        except DirectorError as exc:
            raise DirectorError(f'SpatialDirector Director Compiler: {exc}') from exc
        report = _placeholder_diagnostics(packet, draft, prompt, director_response,
                                          tuple(recovered) + tuple(notes), failures)
        return io.NodeOutput(prompt, json.dumps(report, ensure_ascii=False, indent=2))

    @classmethod
    def _execute_semantic(cls, director_packet, director_response, validation_stage='CORRECTOR') -> io.NodeOutput:
        """The semantic contract path: write first, verify by the auditor second.

        The finished six-field prompt is checked by the deterministic final gate:
        structure, task type, retention vocabulary, reference bindings, montage
        labels and the canonical speech contract.  Only confirmed formal errors
        are repaired.  The forward and backward semantic audit still belongs to
        the existing DeepSeek Auditor, which receives the same contract plus this
        prompt.
        """
        try:
            contract, _ = load_semantic_packet(director_packet)
            prompt = (director_response or '').strip()
            stage = 'COMPILER' if validation_stage == 'COMPILER' else 'CORRECTOR'
            before_sha = hashlib.sha256(prompt.encode('utf-8')).hexdigest()
            # Deterministic speech assembly: the protected typed events are the only
            # source of dialogue.  This runs identically for COMPILER and CORRECTOR and
            # is idempotent, so a second pass over an already compiled prompt is a no-op.
            from .speech_assembly import SpeechAssemblyError, build_speech_plan, expand_speech_slots
            from .identity_normalizer import normalize_identities
            context = prompt_context(contract)
            # Canonical identity normalization must precede speech restoration in
            # both COMPILER and CORRECTOR; otherwise the assembler writes canonical
            # identities next to a model-permuted character dictionary.
            prompt, identity_report = normalize_identities(prompt, context)
            if context.deterministic_speech:
                try:
                    plan = build_speech_plan(context)
                    prompt, assembly = expand_speech_slots(prompt, context, plan)
                except SpeechAssemblyError as exc:
                    raise DirectorError(f'deterministic speech assembly failed: {exc}') from exc
            else:
                plan = None
                assembly = {'mode': 'LEGACY_PROSE', 'source': 'CONTRACT_PROSE',
                            'heuristic_fallback_used': True,
                            'expected_events': len(context.speech),
                            'compiled_events': 0,
                            'note': 'the contract carries no protected typed speech IR'}
            capture = _final_gate_capture(prompt, contract, stage)
            try:
                prompt, gate = finalize_h3_prompt(
                    prompt, contract, allow_draft=(stage == 'COMPILER'),
                    correction_mode=(stage == 'CORRECTOR'))
            except DirectorError as exc:
                _delivery_capture(capture, {'status':'FAIL', 'stage':stage,
                                  'context_id':contract.context_id, 'before_sha256':before_sha,
                                  'error':str(exc)})
                raise DirectorError(
                    str(exc) + (f' [gate diagnostics: {capture}]' if capture else '')
                ) from exc
        except DirectorError as exc:
            raise DirectorError(f'SpatialDirector Director Compiler: {exc}') from exc
        report = semantic_diagnostics(contract)
        report.update({
            'mode': 'SEMANTIC CONTRACT',
            'status': gate.status,
            'formal_status': 'FAIL' if gate.has_critical or gate.status == 'DRAFT_NEEDS_CORRECTION' else 'UNVERIFIED' if any(v != 'PASS' for k,v in gate.checks
                         if k not in ('spatial_semantics','actual_media_routing','generated_video','cast_lock','staging_lock')) else 'PASS',
            'repair_count': len(gate.repairs),
            'stage': stage,
            'speech_assembly': assembly,
            'speech_slots': ([item.slot for item in plan.events] if plan is not None else []),
            'before_sha256': before_sha,
            'after_sha256': hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
            'identity_normalization': identity_report,
            'delivery_contract': json.loads(contract.delivery_spec_json) if contract.delivery_spec_json else None,
            'semantic_status': 'UNVERIFIED: protected exact guards are checked, free prose and generated video are not proven',
            'final_gate': gate.to_json(),
            'lengths': {
                'director_response_characters': len(director_response or ''),
                'h3_prompt_characters': len(prompt),
                'h3_prompt_words': len(prompt.split()),
                'contract_characters': len(json.dumps(contract.to_json(), ensure_ascii=False)),
            },
            'headings': [{'field': heading, 'present': f'{heading}:' in prompt,
                          'position': prompt.find(f'{heading}:')}
                         for heading in HEADINGS],
        })
        _delivery_capture(capture, report, prompt)
        if gate.status in ('UNVERIFIED', 'PARTIALLY_REPAIRED', 'DRAFT_NEEDS_CORRECTION'):
            print('[SpatialDirector] WARNING:', stage, contract.context_id, gate.status,
                  '; '.join([f'{x.code}: {x.detail}' for x in gate.findings] + list(gate.unverified)))
        return io.NodeOutput(prompt, json.dumps(report, ensure_ascii=False, indent=2))
