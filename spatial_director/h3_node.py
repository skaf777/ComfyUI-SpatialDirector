"""ComfyUI node that runs the existing H3 compiler on a SpatialDirector PROMPT.

The compiler stays in ``spatial_director/h3_compiler``; this module only adapts
the node boundary.  Geometry, serialization and validation are not reimplemented
here.
"""
from __future__ import annotations

import json
import re

from comfy_api.latest import io, ui

from .h3_compiler.candidate import candidate
from .h3_compiler.dialogue import extract_authored_speech
from .h3_compiler.ir import CompileError
from .h3_compiler.parse_v4 import parse_v4
from .semantic_v2.contract import looks_like_contract
from .semantic_v2.pipeline import SemanticCompileError, compile_contract

CATEGORY = "SpatialDirector"


def _author_lines(source: str):
    return [line.strip() for line in source.replace('\r\n', '\n').replace('\r', '\n').splitlines()
            if line.strip()]


def _appearance(source: str, facts):
    by_picture = {entity.picture: entity for entity in facts.entities
                  if entity.kind == 'character' and entity.picture is not None}
    entries = []
    for line in _author_lines(source):
        match = re.fullmatch(r'<Picture (\d+)>:\s*(.+)', line)
        if not match:
            continue
        picture = int(match[1])
        entity = by_picture.get(picture)
        if entity is None:
            continue
        body = match[2]
        split = re.match(r'[^.]+\.\s*(.+)', body)
        description = split[1].strip() if split else body
        entries.append({'entity_id': entity.source_id, 'description': description,
                        'pronoun': 'they', 'source_quote': line})
    return entries


def _environment(source: str):
    lines = source.replace('\r\n', '\n').replace('\r', '\n').splitlines()
    for index, line in enumerate(lines):
        if line.strip() != '[SCENE LOCK]':
            continue
        paragraph = []
        for following in lines[index + 1:]:
            stripped = following.strip()
            if (not stripped or stripped.startswith('[') or stripped.startswith('<Picture ')
                    or stripped.startswith('Initial staging:')):
                if paragraph:
                    break
                continue
            paragraph.append(stripped)
        if not paragraph:
            return None
        description = ' '.join(paragraph)
        return {'description': description, 'source_quote': paragraph[0]}
    return None


def _dialogue(source: str, facts):
    entries = []
    for speech in extract_authored_speech(facts):
        quote = speech.source_quote or next(
            (line for line in _author_lines(source)
             if 'says in' in line.lower() and speech.text in line), speech.text)
        entries.append({'actor_id': speech.actor_id, 'start_s': str(speech.start_s),
                        'end_s': str(speech.end_s), 'language': speech.language,
                        'text': speech.text, 'delivery': '', 'source_quote': quote})
    return entries


def performance_from_v4(source: str) -> str:
    """Build the compiler's performance document from the V4 author section.

    This is a deterministic adapter, not a second compiler.  It supplies exactly
    the fields the existing candidate requires: appearance, labels, environment,
    dialogue and an empty event list.  Curated performance JSON overrides it.
    """
    facts = parse_v4(source)
    labels = [{'entity_id': entity.source_id, 'english_name': entity.name}
              for entity in facts.entities]
    appearance = _appearance(source, facts)
    visible = {fact.subjects[0] for fact in facts.facts
               if fact.relation == 'CHARACTER_BOUNDS'}
    covered = {item['entity_id'] for item in appearance}
    missing = sorted(visible - covered)
    if missing:
        raise CompileError('appearance is missing for visible character(s): ' +
                           ', '.join(missing) +
                           '; connect PERFORMANCE_JSON for the full six-field prompt')
    environment = _environment(source)
    if environment is None:
        raise CompileError('the V4 author section has no [SCENE LOCK] environment; '
                           'connect PERFORMANCE_JSON')
    document = {
        'schema': 'spatialdirector.h3.performance/1',
        'appearance': appearance,
        'labels': labels,
        'environment': environment,
        'events': [],
        'dialogue': _dialogue(source, facts),
        'soundscape': None,
        'music': None,
    }
    return json.dumps(document, ensure_ascii=False)


class SpatialDirectorH3Compiler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SpatialDirectorH3Compiler",
            display_name="SpatialDirector H3 Compiler",
            category=CATEGORY,
            description="Compiles SpatialDirector Render's PROMPT or SPATIAL_FACTS_JSON into the six-field "
                        "MiniMax H3 prompt with a programmatic compiler. A versioned spatial-facts JSON "
                        "runs the deterministic Semantic Compiler V2.0; Semantic Compiler Input V4 stays "
                        "available as the explicit legacy mode. No LLM is used and there is no fallback.",
            inputs=[
                io.String.Input("prompt", display_name="SOURCE: SPATIAL_FACTS_JSON / PROMPT", multiline=True, default="",
                                tooltip="Connect SpatialDirector Render SPATIAL_FACTS_JSON for the structured "
                                        "Semantic Compiler / DIRECT TEMPLATE (required when DIRECT TEMPLATE is ON). "
                                        "With DIRECT TEMPLATE OFF you may also connect Render PROMPT (V4 text). "
                                        "Never connect COMPILER_INPUT or CAMERA_JSON."),
                io.String.Input("performance_json", display_name="PERFORMANCE_JSON (optional)", multiline=True,
                                optional=True, default="",
                                tooltip="Optional schema spatialdirector.h3.performance/1 document with curated "
                                        "appearance, labels, events and dialogue. Leave empty to read appearance, "
                                        "environment and speech from the connected SOURCE. Provide it only to "
                                        "override the authored performance."),
                io.Boolean.Input("direct_template", display_name="DIRECT TEMPLATE", optional=True,
                                 default=False, tooltip="ON requires SPATIAL_FACTS_JSON and builds the direct spatial "
                                                         "template plus the author source block for the editor. "
                                                         "OFF uses the standard Semantic Compiler / V4 path."),
            ],
            outputs=[io.String.Output(display_name="H3_PROMPT")],
        )

    @classmethod
    def execute(cls, prompt, performance_json="", direct_template=False) -> io.NodeOutput:
        source = (prompt or '').lstrip('\ufeff')
        if not source.strip():
            raise ValueError('SpatialDirector H3 Compiler: PROMPT is empty')
        if direct_template:
            if not looks_like_contract(source):
                raise ValueError('SpatialDirector H3 Compiler: DIRECT TEMPLATE requires SPATIAL_FACTS_JSON')
            from .semantic_v2.direct_pipeline import compile_direct_contract
            try:
                return io.NodeOutput(compile_direct_contract(source, (performance_json or '').strip()))
            except (SemanticCompileError, ValueError) as exc:
                raise ValueError(f'SpatialDirector H3 Compiler: {exc}') from exc
        if looks_like_contract(source):
            try:
                result = compile_contract(source, (performance_json or '').strip())
            except SemanticCompileError as exc:
                raise ValueError(f'SpatialDirector H3 Compiler: {exc}') from exc
            if result.editor_diagnostics:
                return io.NodeOutput(result.prompt,
                                     ui=ui.PreviewText('\n'.join(result.editor_diagnostics)))
            return io.NodeOutput(result.prompt)
        if '[SPATIAL_TEXT]' in source or '[RENDERED_EDIT]' in source:
            raise ValueError('SpatialDirector H3 Compiler: connect SpatialDirector Render PROMPT '
                             'or SPATIAL_FACTS_JSON, not COMPILER_INPUT')
        performance = (performance_json or '').strip()
        if not performance:
            try:
                performance = performance_from_v4(source)
            except CompileError as exc:
                raise ValueError(f'SpatialDirector H3 Compiler: {exc}') from exc
        try:
            text, _trace = candidate(source, performance)
        except CompileError as exc:
            raise ValueError(f'SpatialDirector H3 Compiler: {exc}') from exc
        return io.NodeOutput(text)
