"""Protected compilation boundary and coverage report.

The current plan only realizes station groups. Never publish a partial result as
an H3 prompt: unsupported critical input lines remain explicitly unverified.
"""
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
import hashlib
import json
import re
from .ir import CompileError, TakeFacts
from .parse_v4 import parse_v4
from .performance import validate_performance
from .plan import plan_spatial
from .realize import SpatialBlocks, realize_spatial


@dataclass(frozen=True)
class CompileResult:
    prompt: str | None
    diagnostics: tuple[str, ...]
    fact_trace: dict
    spatial_sha256: str
    status: str
    spatial: str


def _labels(facts, performance_json):
    labels = {entity.source_id: entity.name for entity in facts.entities}
    if performance_json is None:
        return labels
    try:
        data = json.loads(performance_json)
    except (TypeError, json.JSONDecodeError) as exc:
        raise CompileError('performance must be valid JSON') from exc
    if not isinstance(data, dict) or not isinstance(data.get('labels'), list):
        raise CompileError('performance labels must be an array')
    seen = set()
    for item in data['labels']:
        if not isinstance(item, dict) or set(item) != {'entity_id', 'english_name'}:
            raise CompileError('invalid label entry')
        identity, name = item['entity_id'], item['english_name']
        if not isinstance(identity, str) or identity not in labels or identity in seen:
            raise CompileError('unknown or duplicate label identity')
        if not isinstance(name, str) or not name.strip() or any(ch in name for ch in '\r\n<>'):
            raise CompileError('invalid label')
        seen.add(identity)
        labels[identity] = name
    return labels


def _trace(facts, blocks):
    facts_by_line = {}
    for fact in facts.facts:
        for number in fact.evidence_lines:
            facts_by_line.setdefault(number, []).append(fact.id)
    clause_ids = {fact_id for clause in blocks.clauses for fact_id in clause.fact_ids}
    rows = []
    for section, lines in facts.source_sections:
        grid = False
        for number, line in lines:
            if line in ('SCREEN MAP', '[WORLD MAP]'):
                grid = True
            identifiers = facts_by_line.get(number, [])
            if grid:
                status, reason = 'IGNORED', 'map grid is not a source of spatial inference'
            elif section == 'APPEARANCE AND PERFORMANCE':
                status, reason = 'AUTHOR_INPUT', 'validated separately as performance or dialogue'
            elif not line.strip():
                status, reason = 'IGNORED', 'blank line'
            elif any(item in clause_ids for item in identifiers):
                status, reason = 'PARTIAL', 'a station clause uses this fact; complete semantic coverage is not yet established'
            else:
                status, reason = 'UNVERIFIED', 'no complete parsing and realization rule for this input line'
            rows.append({'line': number, 'section': section, 'text': line,
                         'fact_ids': identifiers, 'status': status, 'reason': reason})
            if line in ('[/SCREEN MAP]', '[/WORLD MAP]'):
                grid = False
    trace = {'source_sha256': facts.source_sha256, 'spatial_sha256': blocks.spatial_sha256,
            'labels': dict(blocks.labels), 'clauses': [
                {'scope': clause.scope, 'text': clause.text, 'fact_ids': clause.fact_ids}
                for clause in blocks.clauses], 'source_lines': rows}
    trace.update(_coverage(facts, rows, clause_ids))
    return trace


def _json_value(value):
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


def _coverage(facts, rows, clause_ids):
    """Deduplicate only parsed facts with identical meaning and temporal scope.

    Unparsed lines remain candidates, not claimed facts or known duplicates.
    """
    unique = {}
    for fact in facts.facts:
        if fact.relation == 'FRAME_INTERVAL':
            continue
        parts = [(fact.relation, fact.value, fact.units, fact.measurement)]
        if fact.relation == 'CHARACTER_BOUNDS':
            parts = [('SCREEN_X_BOUNDS', fact.value[:2], '%', 'screen width bounds'),
                     ('SCREEN_Y_BOUNDS', fact.value[2:4], '%', 'screen height bounds'),
                     ('APPARENT_HEIGHT', fact.value[4], '%', 'apparent height')]
        elif fact.relation == 'OBJECT_SCREEN_BOUNDS':
            status, bounds, depth = fact.value
            parts = [('VISIBILITY', status, None, 'initial visibility status'),
                     ('SCREEN_X_BOUNDS', bounds[:2], '%', 'screen width bounds'),
                     ('SCREEN_Y_BOUNDS', bounds[2:], '%', 'screen height bounds')]
            if depth:
                parts.append(('SCREEN_DEPTH', depth, 'm', depth[0]))
        for relation, value, units, measurement in parts:
            key = json.dumps([relation, fact.subjects, _json_value(value), units,
                          fact.coordinate_frame, measurement, fact.shot_id,
                          _json_value(fact.start_s), _json_value(fact.end_s), fact.certainty],
                         ensure_ascii=False, separators=(',', ':'))
            if key not in unique:
                unique[key] = {'relation': relation, 'subjects': fact.subjects,
                               'value': _json_value(value), 'units': units, 'measurement': measurement,
                               'scope': fact.shot_id or 'world',
                               'start_s': _json_value(fact.start_s), 'end_s': _json_value(fact.end_s),
                               'fact_ids': [], 'evidence_lines': [], 'coverage': 'uncovered'}
            item = unique[key]
            item['fact_ids'].append(fact.id)
            item['evidence_lines'].extend(fact.evidence_lines)
            if fact.id in clause_ids:
                item['coverage'] = 'partial'
    unique_facts = list(unique.values())
    parsed_lines = {line for fact in facts.facts for line in fact.evidence_lines}
    duplicate_lines = {line for fact in unique_facts for line in fact['evidence_lines'][1:]}
    service_prefixes = ('AUTHORITY |', 'World axes:', 'Mapped wall extent:', 'Placement notes:',
                        'Scene limitations:', 'Sync:', 'Distances are centre-to-centre',
                        'Start-of-take staging;', 'PERIPHERAL VIEW |', 'Rendered interval:',
                        'Composition facts describe frame ', 'The authored camera was corrected',
                        'Horizontal screen overlap is a screen relationship')
    headings = re.compile(r'^(?:\[/?[^]]+\]|[A-Z][A-Z /:]+|Architecture:|CAMERAS \().*$')
    candidates = []
    category_counts = {'required': 0, 'duplicate': 0, 'service': 0}
    for row in rows:
        if row['status'] not in ('UNVERIFIED', 'PARTIAL'):
            continue
        line = row['line']
        text = row['text'].strip()
        if line in duplicate_lines:
            category, reason = 'duplicate', 'identical parsed fact including scope and evidence type'
        elif (text.startswith(service_prefixes) or headings.fullmatch(text)
              or row['section'] == 'SPATIAL SYMBOLIC MAP' and (
                  text.startswith(('CODE |', 'WORLD MAP represents', 'SCREEN MAP represents',
                      'Grid cells ', 'Exact spatial facts ', 'Shared cells ', 'Entity identity ')))):
            category, reason = 'service', 'format, registry metadata or diagnostic context'
        else:
            category = 'required'
            reason = ('parsed fact with incomplete semantic coverage' if line in parsed_lines else
                      'unparsed source; its independent semantic content is not yet known')
        category_counts[category] += 1
        candidates.append({'line': line, 'section': row['section'], 'category': category, 'reason': reason})
    return {'unique_spatial_facts': unique_facts,
            'unique_fact_counts': {'total': len(unique_facts),
                                   'partial': sum(f['coverage'] == 'partial' for f in unique_facts),
                                   'uncovered': sum(f['coverage'] == 'uncovered' for f in unique_facts)},
            'source_line_triage': candidates, 'source_line_category_counts': category_counts,
            'coverage_limit': 'Only parsed facts can be deduplicated. Unparsed lines are conservatively retained for review; they are not counted as unique facts.'}


def _spatial_hash(blocks):
    payload = {'labels': blocks.labels,
               'clauses': [(c.scope, c.text, c.fact_ids) for c in blocks.clauses]}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def assemble_h3(facts: TakeFacts, blocks: SpatialBlocks, performance) -> CompileResult:
    if _spatial_hash(blocks) != blocks.spatial_sha256:
        raise CompileError('spatial blocks or labels changed after realization')
    trace = _trace(facts, blocks)
    coverage = trace['unique_fact_counts']
    candidates = trace['source_line_category_counts']['required']
    diagnostics = tuple(blocks.limitations) + (
        f"UNVERIFIED: {coverage['total']} parsed unique facts lack proven full semantic coverage; {candidates} source lines require spatial review",
        'UNVERIFIED: protected six-field H3 assembly has not been implemented',
    )
    return CompileResult(None, diagnostics, trace, blocks.spatial_sha256, 'FAIL', blocks.text)


def compile_h3(semantic_text: str, performance_json: str | None = None) -> CompileResult:
    facts = parse_v4(semantic_text)
    blocks = realize_spatial(plan_spatial(facts), _labels(facts, performance_json),
                             {entity.source_id: entity.picture for entity in facts.entities})
    result = assemble_h3(facts, blocks, None)
    if performance_json is None:
        return result
    try:
        validate_performance(performance_json, facts)
    except CompileError as exc:
        return CompileResult(None, result.diagnostics + (str(exc),), result.fact_trace,
                             result.spatial_sha256, 'FAIL', result.spatial)
    return result
