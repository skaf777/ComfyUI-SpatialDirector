"""Compilation manifest and protected-fragment integrity.

Each spatial fragment records the template that produced it, the parameters
taken from the facts and every fact id it expresses.  A fact expressed by its own
clause is ``direct``; a fact folded into a group sentence is ``aggregated``.
Facts that are deliberately not rendered are recorded as ``redundant``,
``technical`` or ``excluded`` with the reason.  The manifest is internal: it is
never sent to MiniMax H3.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json

from .facts import FactRegistry
from .planner import FactPlan, FactRole


class ManifestError(ValueError):
    """A protected fragment or its fact trace is missing or has changed."""


@dataclass(frozen=True)
class Fragment:
    fragment_id: str
    section: str
    text: str
    fact_ids: tuple[str, ...]
    template_id: str
    protected: bool
    parameters: dict = field(default_factory=dict)
    checksum: str = ''
    direct_fact_ids: tuple[str, ...] = ()

    def with_checksum(self) -> 'Fragment':
        return Fragment(self.fragment_id, self.section, self.text, self.fact_ids,
                        self.template_id, self.protected, self.parameters,
                        _checksum(self), self.direct_fact_ids)


@dataclass(frozen=True)
class Manifest:
    fragments: tuple[Fragment, ...]
    fact_ids: tuple[str, ...]
    coverage: dict
    exclusions: tuple[tuple[str, str], ...]
    sha256: str
    fact_status: tuple[tuple[str, str, str, str], ...] = ()

    def texts(self, section: str) -> tuple[str, ...]:
        return tuple(fragment.text for fragment in self.fragments if fragment.section == section)

    def to_dict(self) -> dict:
        return {
            'fragments': [{'fragment_id': item.fragment_id, 'section': item.section,
                           'fact_ids': list(item.fact_ids),
                           'direct_fact_ids': list(item.direct_fact_ids),
                           'template_id': item.template_id,
                           'protected': item.protected, 'checksum': item.checksum,
                           'parameters': item.parameters} for item in self.fragments],
            'fact_ids': list(self.fact_ids),
            'coverage': self.coverage,
            'exclusions': [{'fact_id': fact_id, 'reason': reason}
                           for fact_id, reason in self.exclusions],
            'facts': [{'fact_id': fact_id, 'status': status, 'reason': reason,
                       'fragment_id': fragment_id}
                      for fact_id, status, reason, fragment_id in self.fact_status],
            'sha256': self.sha256,
        }


def _checksum(fragment: Fragment) -> str:
    payload = json.dumps({'fragment_id': fragment.fragment_id, 'section': fragment.section,
                          'text': fragment.text, 'fact_ids': list(fragment.fact_ids),
                          'direct_fact_ids': list(fragment.direct_fact_ids),
                          'template_id': fragment.template_id,
                          'parameters': fragment.parameters},
                         sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def build_manifest(fragments, plan: FactPlan, exclusions=()) -> Manifest:
    sealed = tuple(fragment.with_checksum() for fragment in fragments)
    used_by: dict[str, str] = {}
    direct: set[str] = set()
    for fragment in sealed:
        for fact_id in fragment.fact_ids:
            used_by.setdefault(fact_id, fragment.fragment_id)
        direct |= set(fragment.direct_fact_ids)
    used = set(used_by)
    required = {fact.fact_id for fact in plan.required}
    compositional = {fact.fact_id for fact in plan.contextual}
    missing = tuple(sorted(required - used))
    missing_contextual = tuple(sorted(compositional - used))

    redundant = {fact.fact_id for fact in plan.redundant}
    technical = {fact.fact_id for fact in plan.technical}
    status: list[tuple[str, str, str, str]] = []
    for fact in plan.registry.facts:
        fact_id = fact.fact_id
        if fact_id in direct:
            status.append((fact_id, 'direct', plan.reasons.get(fact_id, ''),
                           used_by.get(fact_id, '')))
        elif fact_id in used:
            status.append((fact_id, 'aggregated',
                           plan.reasons.get(fact_id, 'folded into a group sentence'),
                           used_by[fact_id]))
        elif fact_id in redundant:
            status.append((fact_id, 'redundant', plan.reasons.get(fact_id, ''),
                           ''))
        elif fact_id in technical:
            status.append((fact_id, 'technical', plan.reasons.get(fact_id, ''),
                           ''))
        else:
            reason = plan.reasons.get(fact_id, '') or plan.roles.get(
                fact_id, FactRole.SUPPORTING).value
            reason = (reason + '; retained in the JSON, not needed for reproduction'
                      if reason else 'retained in the JSON, not needed for reproduction')
            status.append((fact_id, 'excluded', reason, ''))
    counts = {name: sum(1 for item in status if item[1] == name)
              for name in ('direct', 'aggregated', 'redundant', 'technical', 'excluded')}
    coverage = {
        'required_facts': len(required),
        'expressed_required': len(required & used),
        'missing_required': list(missing),
        'compositional_facts': len(compositional),
        'expressed_compositional': len(compositional & used),
        'missing_compositional': list(missing_contextual),
        'fragments': len(sealed),
        'protected_fragments': sum(1 for fragment in sealed if fragment.protected),
        'direct': counts['direct'],
        'aggregated': counts['aggregated'],
        'redundant': counts['redundant'],
        'technical': counts['technical'],
        'excluded': counts['excluded'],
    }
    all_exclusions = list(plan.exclusions) + list(exclusions)
    for fact_id in sorted(required - used):
        all_exclusions.append((fact_id, 'critical fact is not expressed by any fragment'))
    for fact_id in sorted(compositional - used):
        all_exclusions.append((fact_id, 'compositional fact is not expressed by any fragment'))
    payload = {'fragments': [fragment.checksum for fragment in sealed],
               'coverage': coverage,
               'facts': [list(item) for item in status],
               'exclusions': [list(item) for item in all_exclusions]}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                      separators=(',', ':')).encode('utf-8')).hexdigest()
    return Manifest(sealed, tuple(sorted(used)), coverage, tuple(all_exclusions), digest,
                    tuple(status))


def verify_manifest(manifest: Manifest, registry: FactRegistry) -> None:
    """Reject edited text, unknown fact ids and broken protected fragments."""
    from .realize import render_template
    known = set(registry.by_id())
    if not manifest.fragments:
        raise ManifestError('manifest has no fragments')
    for fragment in manifest.fragments:
        if _checksum(fragment) != fragment.checksum:
            raise ManifestError(f'{fragment.fragment_id}: checksum changed')
        for fact_id in fragment.fact_ids:
            if fact_id not in known:
                raise ManifestError(f'{fragment.fragment_id}: unknown fact {fact_id}')
        for fact_id in fragment.direct_fact_ids:
            if fact_id not in fragment.fact_ids:
                raise ManifestError(f'{fragment.fragment_id}: direct fact {fact_id} is not '
                                    'part of the fragment trace')
        if fragment.protected and not fragment.fact_ids:
            raise ManifestError(f'{fragment.fragment_id}: protected fragment has no fact trace')
        try:
            expected = render_template(fragment.template_id, fragment.parameters)
        except KeyError as exc:
            raise ManifestError(f'{fragment.fragment_id}: unknown template '
                                f'{fragment.template_id!r}') from exc
        if expected != fragment.text:
            raise ManifestError(f'{fragment.fragment_id}: text differs from its typed parameters')
