"""Direct geometry assembly with the author source kept outside the H3 sections."""
from dataclasses import replace
from decimal import Decimal, InvalidOperation
import json
import re

from .assembly import (_retention, _soundscape, subject_fragments, video_fragment,
                       _performance_paragraphs)
from .contract import ContractError, parse_contract
from .direct_template import compile_direct_geometry
from .pipeline import SemanticCompileError, _performance, _take_facts
from .planner import FactPlan
from .realize import Realizer
from ..h3_compiler.assemble import _labels
from ..h3_compiler.ir import CompileError
from ..speech_events import _generated_block


def _author_source(text):
    start = re.search(r'(?m)^\[TAKE PROMPT\]\s*$', text)
    take = ''
    if start:
        end = re.search(r'(?m)^\[[^\]\r\n]+\]\s*$', text[start.end():])
        take = text[start.start():start.end() + end.start() if end else len(text)].strip()
    scene = re.search(r'(?m)^\[SCENE LOCK\][ \t]*\r?$', text)
    if not scene:
        return take
    boundary = re.search(r'(?m)^[ \t]*(?:WORLD SPATIAL RELATIONS|\[TAKE PROMPT\])[ \t]*\r?$',
                         text[scene.end():])
    scene_text = text[scene.start():scene.end() + boundary.start() if boundary else len(text)]
    return scene_text + ('' if not take or scene_text.endswith('\n') else '\n') + take


def compile_direct_contract(source, performance_json=''):
    try:
        parsed = parse_contract(source)
    except ContractError as exc:
        raise SemanticCompileError(str(exc)) from exc
    registry = parsed.registry
    if not registry.speech_complete:
        raise SemanticCompileError('structured speech block is incomplete: ' +
                                   ('; '.join(registry.speech_unresolved) or 'unresolved speech lines'))
    labels = None
    if performance_json:
        try:
            raw = json.loads(performance_json)
            if isinstance(raw, dict) and 'labels' in raw:
                labels = _labels(_take_facts(registry), performance_json)
        except (ValueError, CompileError) as exc:
            raise SemanticCompileError(str(exc)) from exc

    # The existing helper owns reference numbering and opening geometry. No
    # content planning or legacy text realization is performed in this mode.
    plan = FactPlan(registry, registry.facts, (), (), (), (), ())
    helper = Realizer(plan, labels)
    bindings = helper.bindings()
    numbers = dict(bindings.subject_numbers)
    performance, _, _ = _performance(registry, bindings.visible_characters, performance_json)
    performance = replace(performance, environment={
        'description': 'The physical environment and materials from the reference Pictures.',
        'source_quote': ''}, directions=None, events=())
    links = {shot.shot_id: [(opening, targets) for opening, targets, _ in
                            helper.opening_links(shot.shot_id)] for shot in registry.shots}
    blocks = compile_direct_geometry(json.loads(source.lstrip('\ufeff')), names=labels,
                                     opening_links=links, subject_ids=numbers)
    definitions = [fragment.text for fragment in subject_fragments(bindings, performance, registry)]
    definitions.extend((blocks['world'], video_fragment(registry.scene_type).text))

    shots = sorted(registry.shots, key=lambda shot: shot.index)
    voices = {}
    for event in sorted(registry.speech, key=lambda event: (event.start_s, event.actor_id)):
        voices.setdefault(event.actor_id, f'S{len(voices) + 1}')
    # The original structured speech block can carry an addressee which the
    # current semantic contract does not retain as a typed field.
    speech_source = _generated_block(registry.author_text) or {}
    originals = {event.get('event_id'): event for event in speech_source.get('events', [])}
    detailed = []
    for shot in shots:
        if any(event.start_s < shot.start_s < event.end_s for event in registry.speech):
            detailed.append('<scenetrans>\n<scenetrans>')
        detailed.append(blocks['shots'][shot.shot_id])
        paragraphs = _performance_paragraphs(shot.shot_id, performance, bindings, registry,
                                              registry.shot_map(), voices)
        # Add the already-bound picture and an explicitly structured addressee.
        for event in registry.speech:
            if not (shot.start_s <= event.start_s < shot.end_s):
                continue
            label = dict(bindings.labels).get(event.actor_id, event.actor_id)
            marker = f'<Subject {numbers[event.actor_id]}> {label}' if event.actor_id in numbers else label
            original = originals.get(event.event_id, {})
            try:
                same_time = (Decimal(str(original.get('start_s'))) == event.start_s and
                             Decimal(str(original.get('end_s'))) == event.end_s)
            except InvalidOperation:
                same_time = False
            same_event = (original.get('actor_id') == event.actor_id and
                          original.get('text') == event.text and same_time)
            addressee = original.get('addressee') if same_event else None
            replacement = marker + f' (<Picture {event.picture}>)'
            if addressee:
                replacement += f', addressing {addressee}'
            paragraphs = [line.replace(marker, replacement, 1) if marker in line else line
                          for line in paragraphs]
        detailed.extend(paragraphs)
    sections = (
        ('subject_definitions', '\n'.join(definitions)),
        ('summary', blocks['summary']),
        ('retention_analysis', _retention(bindings, performance, registry)),
        ('detailed_description', '\n\n'.join(detailed)),
        ('overall_soundscape', _soundscape(performance, bindings)),
        ('non_diegetic_music', performance.music or 'N/A'),
    )
    prompt = '\n\n'.join(f'{name}:\n{body}' for name, body in sections)
    return (prompt + '\n\n[AUTHOR PERFORMANCE SOURCE]\n'
            'For DeepSeek Editor only; do not send this source block to H3. Extract performance '
            'from the source; when spatial claims conflict, the calculated geometry above takes '
            'precedence.\n\n' + _author_source(registry.author_text) +
            '\n[/AUTHOR PERFORMANCE SOURCE]\n')
