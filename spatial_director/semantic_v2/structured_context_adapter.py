"""Typed view of the resolved context carried by the structured contract."""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import hashlib
import re

from .contract import ContractError


@dataclass(frozen=True)
class ContextRecord:
    record_id: str
    section: str
    kind: str
    entity_ids: tuple[str, ...]
    shot_id: str | None
    fact_ids: tuple[str, ...]
    protected: bool
    status: str
    data: dict | None


@dataclass(frozen=True)
class Identity:
    label: str
    subject_number: int
    picture_number: int | None
    description: str


@dataclass(frozen=True)
class Environment:
    label: str
    subject_number: int
    description: str = ''


@dataclass(frozen=True)
class Shot:
    number: int
    shot_id: str
    displayed_start: Decimal
    displayed_end: Decimal
    first_frame: int
    last_frame: int


@dataclass(frozen=True)
class StructuredCard:
    title: str
    identities: tuple[Identity, ...]
    environment: Environment | None
    environment_pictures: tuple[int, ...]
    environment_text: str
    shots: tuple[Shot, ...]
    speech: tuple
    video_number: int | None
    records: tuple[ContextRecord, ...]
    codes: dict
    context_header: tuple
    context: dict
    version: str = 'v2.1'
    structured: bool = True


def card_from_sources(parsed, rcs_text):
    if parsed.context_error:
        raise ContractError('structured resolved context unavailable: ' + str(parsed.context_error))
    if parsed.structured_context is None:
        return None
    digest = hashlib.sha256(re.sub(r'\s+', ' ', rcs_text).strip().encode('utf-8')).hexdigest()
    if digest != parsed.rcs_normalized_sha256:
        raise ContractError('RESOLVED_CINEMATIC_SCENE does not match the structured context checksum')
    return build_card_from_context(parsed.registry, parsed.structured_context)


def build_card_from_context(registry, context):
    required = ('metadata', 'records', 'identities', 'shots', 'symbols', 'environment',
                'video', 'audio', 'references', 'performance', 'speech', 'unresolved_entities')
    missing = [key for key in required if key not in context]
    if missing:
        raise ContractError('structured context is missing fields: ' + ', '.join(missing))
    entities = registry.entity_map()
    shots = registry.shot_map()
    facts = registry.by_id()
    unresolved_records = context.get('unresolved_entities', ())
    if not isinstance(unresolved_records, list) or any(
            not isinstance(item, dict) or not isinstance(item.get('entity_id'), str)
            for item in unresolved_records):
        raise ContractError('invalid unresolved entity records')
    unresolved = {item['entity_id'] for item in unresolved_records}
    metadata = context.get('metadata')
    expected = {'entity_count': len(registry.entities), 'character_count': len(registry.characters()),
                'shot_count': len(registry.shots), 'fact_count': len(registry.facts),
                'speech_count': len(registry.speech)}
    if not isinstance(metadata, dict) or any(metadata.get(key) != value for key, value in expected.items()):
        raise ContractError(f'structured context counts disagree with registry: expected {expected!r}, got {metadata!r}')
    declared_shots = context.get('shots')
    if not isinstance(declared_shots, list) or len(declared_shots) != len(registry.shots):
        raise ContractError('structured context shot list disagrees with registry')
    for raw, shot in zip(declared_shots, registry.shots):
        try:
            same_time = (isinstance(raw, dict) and Decimal(str(raw.get('start_s'))) == shot.start_s
                         and Decimal(str(raw.get('end_s'))) == shot.end_s)
        except InvalidOperation:
            same_time = False
        if (not isinstance(raw, dict) or raw.get('shot_id') != shot.shot_id
                or raw.get('index') != shot.index or raw.get('frame_indices') != list(shot.frame_indices)
                or not same_time):
            raise ContractError(f'{shot.shot_id}: structured context shot identity or frames disagree')
    speech = context.get('speech')
    if not isinstance(speech, dict) or speech.get('event_ids') != [item.event_id for item in registry.speech]:
        raise ContractError('structured context speech event identities disagree with registry')
    raw_records = context.get('records')
    if not isinstance(raw_records, list):
        raise ContractError('structured context records are missing')
    if metadata.get('record_count') != len(raw_records):
        raise ContractError('structured context record count disagrees with records')
    records = []
    used = set()
    for raw in raw_records:
        if not isinstance(raw, dict):
            raise ContractError('invalid structured context record')
        record_id = raw.get('record_id')
        if not isinstance(record_id, str) or not record_id or record_id in used:
            raise ContractError(f'invalid or duplicate context record id {record_id!r}')
        used.add(record_id)
        if (not isinstance(raw.get('section'), str) or not isinstance(raw.get('kind'), str)
                or not raw['kind'] or not isinstance(raw.get('entity_ids'), list)
                or not isinstance(raw.get('fact_ids'), list)
                or any(not isinstance(item, str) for item in raw['fact_ids'])
                or any(item is not None and not isinstance(item, str) for item in raw['entity_ids'])
                or type(raw.get('protected')) is not bool or not isinstance(raw.get('data'), dict)
                or raw.get('status') not in ('DIRECT', 'EQUIVALENT', 'DUPLICATE', 'UNAVAILABLE',
                                             'UNRESOLVED', 'NOT_MAPPED')):
            raise ContractError(f'{record_id}: invalid typed record fields')
        entity_ids = tuple(item for item in raw.get('entity_ids', ()) if item is not None)
        fact_ids = tuple(raw.get('fact_ids', ()))
        if any(item not in entities and item not in unresolved for item in entity_ids):
            raise ContractError(f'{record_id}: unknown context entity {entity_ids!r}')
        if any(item not in facts for item in fact_ids):
            raise ContractError(f'{record_id}: unknown context fact {fact_ids!r}')
        shot_id = raw.get('shot_id')
        if shot_id is not None and shot_id not in shots:
            raise ContractError(f'{record_id}: unknown context shot {shot_id!r}')
        records.append(ContextRecord(record_id, str(raw.get('section') or ''),
                                     str(raw.get('kind') or ''),
                                     tuple(item for item in entity_ids if item in entities), shot_id,
                                     fact_ids, raw['protected'], raw['status'], raw.get('data')))
    identities = []
    seen = set()
    for item in context.get('identities', ()):
        if not isinstance(item, dict):
            raise ContractError('invalid structured identity record')
        entity = entities.get(item.get('entity_id'))
        if entity is None or not entity.is_character or entity.source_id in seen:
            raise ContractError(f'invalid structured identity {item!r}')
        if item.get('picture_number') != entity.picture:
            raise ContractError(f'{entity.source_id}: context Picture does not match registry')
        if item.get('label') != entity.label or type(item.get('subject_number')) is not int or item['subject_number'] <= 0:
            raise ContractError(f'{entity.source_id}: invalid label or Subject binding')
        seen.add(entity.source_id)
        identities.append(Identity(item['label'], int(item['subject_number']),
                                   item.get('picture_number'), item.get('appearance') or ''))
    if seen != {entity.source_id for entity in registry.characters()}:
        raise ContractError('structured identities do not match registry characters')
    numbers = [item.subject_number for item in identities]
    if len(numbers) != len(set(numbers)):
        raise ContractError('structured context repeats a Subject number')
    fps = Decimal(registry.fps)
    result_shots = []
    for shot in sorted(registry.shots, key=lambda item: item.index):
        if not shot.frame_indices:
            raise ContractError(f'{shot.shot_id}: no frame membership')
        first, last = shot.frame_indices[0], shot.frame_indices[-1]
        result_shots.append(Shot(shot.index + 1, shot.shot_id, Decimal(first) / fps,
                                 Decimal(last + 1) / fps, first, last))
    env = context.get('environment') or {}
    if not isinstance(env, dict) or (env.get('identity_pictures') and
            (type(env.get('subject_number')) is not int or env['subject_number'] <= 0)):
        raise ContractError('invalid structured environment reference binding')
    environment = (Environment(env.get('label') or '', env['subject_number'])
                   if env.get('identity_pictures') else None)
    if environment and environment.subject_number in numbers:
        raise ContractError('environment reuses a character Subject number')
    codes = context.get('symbols') or {}
    if (not isinstance(codes, dict) or any(not isinstance(key, str) or not key or value not in entities
                                           for key, value in codes.items())
            or len(codes.values()) != len(set(codes.values()))):
        raise ContractError('structured entity codes are invalid')
    video = context.get('video')
    if (not isinstance(video, dict) or not isinstance(context.get('audio'), dict)
            or not isinstance(context.get('references'), dict)
            or not isinstance(context.get('performance'), dict)
            or (video.get('number') is not None and
                (type(video['number']) is not int or video['number'] <= 0))):
        raise ContractError('invalid structured reference or performance data')
    return StructuredCard(str(context.get('title') or ''), tuple(identities), environment,
                          tuple(env.get('identity_pictures') or ()),
                          env.get('description', env.get('author_text') or ''),
                          tuple(result_shots), (), video.get('number'), tuple(records), codes,
                          (('REGISTRY_SHA256', context['registry_sha256']),), context)
