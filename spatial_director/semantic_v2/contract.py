"""Versioned JSON contract carried over the existing STRING node interfaces.

The contract transports resolved geometry, camera and screen facts from
SpatialDirector Render to the H3 compiler.  It is not a rendered prompt and it
never contains model instructions.

The registry body is the canonical snapshot produced once by the Render node.
Its digest is computed by :mod:`spatial_director.semantic_v2.registry_digest`,
which is the single hashing implementation used by the producer, the consumer
and the Resolved Cinematic Scene header.
"""
from __future__ import annotations

from . import COMPILER_VERSION, SCHEMA
from .facts import FactRegistry, registry_from_json
from .registry_digest import canonical_json_bytes, payload_sha256, registry_snapshot


class ContractError(ValueError):
    """The structured contract is missing, malformed or internally inconsistent."""


def digest(registry: FactRegistry) -> str:
    """Digest of a registry snapshot; delegates to the one canonical form."""
    return payload_sha256(registry_snapshot(registry))


def contract_from_snapshot(snapshot: dict, generator: str = 'SpatialDirector Render') -> dict:
    """Wrap an already formed canonical registry snapshot.

    The snapshot is passed through unchanged: it is the exact payload the Render
    node hands to both ``SPATIAL_FACTS_JSON`` and the Resolved Cinematic Scene.
    """
    return {
        'schema': SCHEMA,
        'compiler': COMPILER_VERSION,
        'generator': generator,
        'numeric_encoding': 'json numbers rounded to six fractional digits',
        'sha256': payload_sha256(snapshot),
        'registry': snapshot,
    }


def contract_from_registry(registry: FactRegistry, generator: str = 'SpatialDirector Render') -> dict:
    return contract_from_snapshot(registry_snapshot(registry), generator)


def dump_contract(contract: dict) -> str:
    return canonical_json_bytes(contract).decode('utf-8')


def looks_like_contract(text: str) -> bool:
    import json
    if not isinstance(text, str):
        return False
    stripped = text.lstrip('\ufeff \t\r\n')
    if not stripped.startswith('{'):
        return False
    try:
        data = json.loads(stripped)
    except (TypeError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and data.get('schema') == SCHEMA


class ParsedContract:
    __slots__ = ('registry', 'sha256', 'generator', 'compiler', 'payload')

    def __init__(self, registry, sha256, generator, compiler, payload=None):
        self.registry = registry
        self.sha256 = sha256
        self.generator = generator
        self.compiler = compiler
        #: The registry body exactly as received on the wire, before parsing.
        self.payload = payload


def parse_contract(text: str) -> ParsedContract:
    import json
    try:
        data = json.loads(text.lstrip('\ufeff'))
    except (TypeError, json.JSONDecodeError) as exc:
        raise ContractError('spatial facts contract is not valid JSON') from exc
    if not isinstance(data, dict):
        raise ContractError('spatial facts contract must be an object')
    if data.get('schema') != SCHEMA:
        raise ContractError(f'unsupported contract schema {data.get("schema")!r}; '
                            f'expected {SCHEMA}')
    body = data.get('registry')
    if not isinstance(body, dict):
        raise ContractError('spatial facts contract has no registry')
    try:
        registry = registry_from_json(body)
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError(f'spatial facts registry is malformed: {exc}') from exc
    actual = payload_sha256(body)
    declared = data.get('sha256')
    if declared is not None and declared != actual:
        raise ContractError('spatial facts contract checksum does not match its registry')
    _validate_identity(registry)
    return ParsedContract(registry, actual, str(data.get('generator') or ''),
                          str(data.get('compiler') or ''), payload=body)


def _validate_identity(registry: FactRegistry) -> None:
    entity_ids = [entity.source_id for entity in registry.entities]
    if len(entity_ids) != len(set(entity_ids)):
        raise ContractError('duplicate source entity id in contract')
    fact_ids = [fact.fact_id for fact in registry.facts]
    if len(fact_ids) != len(set(fact_ids)):
        raise ContractError('duplicate fact id in contract')
    known = set(entity_ids) | {'camera'}
    for fact in registry.facts:
        if fact.subject_id not in known:
            raise ContractError(f'{fact.fact_id}: unknown subject {fact.subject_id!r}')
        if fact.object_id is not None and fact.object_id not in known:
            raise ContractError(f'{fact.fact_id}: unknown object {fact.object_id!r}')
        if fact.object_id == 'camera':
            raise ContractError(f'{fact.fact_id}: the camera cannot be a fact object')
        if fact.shot_id is not None and fact.shot_id not in {shot.shot_id for shot in registry.shots}:
            raise ContractError(f'{fact.fact_id}: unknown shot {fact.shot_id!r}')
    actor_ids = {entity.source_id for entity in registry.entities if entity.is_character}
    for speech in registry.speech:
        if speech.actor_id not in actor_ids:
            raise ContractError(f'{speech.event_id}: speech actor is not a character')
