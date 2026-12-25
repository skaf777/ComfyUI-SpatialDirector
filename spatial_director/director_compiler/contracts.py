"""Immutable transport structures for the SpatialDirector Director Compiler.

The Director Input node resolves the protected spatial package once.  The
Director Compiler node never sees SPATIAL_FACTS_JSON or the RCS again: it
receives the packet below, verifies its checksum and freezes it.

The packet is not a prompt.  It carries the resolved spatial text, the identity
bindings and the authored performance sources exactly as they were selected
before the language model received anything.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import hashlib
import json

PACKET_SCHEMA = 'spatialdirector.director_packet/1'
REQUEST_SCHEMA = 'spatialdirector.director_request/1'
RESPONSE_SCHEMA = 'spatialdirector.director_performance/1'
DIAGNOSTICS_SCHEMA = 'spatialdirector.director_diagnostics/1'


class DirectorError(ValueError):
    """The inputs cannot be compiled without inventing or losing information."""


def format_seconds(value) -> str:
    """Exact Decimal time text with at least three fractional digits."""
    try:
        number = Decimal(value)
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise DirectorError(f'invalid time value {value!r}') from exc
    if not number.is_finite():
        raise DirectorError(f'invalid time value {value!r}')
    if number == number.to_integral_value():
        return f'{number:.3f}'
    rounded = number.quantize(Decimal('0.000001')) if -number.as_tuple().exponent > 6 else number
    text = format(rounded.normalize(), 'f')
    whole, _, fraction = text.partition('.')
    if len(fraction) < 3:
        fraction = (fraction + '000')[:3]
    return f'{whole}.{fraction}'


def canonical_json(payload) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def sha256_payload(payload) -> str:
    return sha256_text(canonical_json(payload))


# --- transport records ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SubjectBinding:
    entity_id: str
    label: str
    subject_number: int
    picture_number: int | None
    proxy_color: str | None
    appearance: str

    def to_json(self) -> dict:
        return {
            'entity_id': self.entity_id,
            'label': self.label,
            'subject_number': self.subject_number,
            'picture_number': self.picture_number,
            'proxy_color': self.proxy_color,
            'appearance': self.appearance,
        }

    @classmethod
    def from_json(cls, data: dict) -> 'SubjectBinding':
        return cls(
            entity_id=str(data['entity_id']),
            label=str(data['label']),
            subject_number=int(data['subject_number']),
            picture_number=None if data.get('picture_number') is None else int(data['picture_number']),
            proxy_color=None if data.get('proxy_color') is None else str(data['proxy_color']),
            appearance=str(data.get('appearance') or ''),
        )


@dataclass(frozen=True)
class SpeechBinding:
    event_id: str
    actor_id: str
    picture: int
    language: str
    text: str
    start_s: Decimal
    end_s: Decimal
    addressee: str | None = None
    addressee_ids: tuple[str, ...] = ()

    def to_json(self) -> dict:
        data = {
            'event_id': self.event_id,
            'actor_id': self.actor_id,
            'picture': self.picture,
            'language': self.language,
            'text': self.text,
            'start_s': format_seconds(self.start_s),
            'end_s': format_seconds(self.end_s),
            'addressee': self.addressee,
        }
        if self.addressee_ids:
            data['addressee_ids'] = list(self.addressee_ids)
        return data

    @classmethod
    def from_json(cls, data: dict) -> 'SpeechBinding':
        return cls(
            event_id=str(data['event_id']),
            actor_id=str(data['actor_id']),
            picture=int(data['picture']),
            language=str(data['language']),
            text=str(data['text']),
            start_s=Decimal(str(data['start_s'])),
            end_s=Decimal(str(data['end_s'])),
            addressee=None if data.get('addressee') is None else str(data['addressee']),
            addressee_ids=tuple(data.get('addressee_ids') or ()),
        )


@dataclass(frozen=True)
class PerformanceSource:
    shot_id: str
    source_id: str
    text: str
    at_s: Decimal | None = None
    end_s: Decimal | None = None

    def to_json(self) -> dict:
        data = {
            'shot_id': self.shot_id,
            'source_id': self.source_id,
            'text': self.text,
            'at_s': None if self.at_s is None else format_seconds(self.at_s),
        }
        if self.end_s is not None:
            data['end_s'] = format_seconds(self.end_s)
        return data

    @classmethod
    def from_json(cls, data: dict) -> 'PerformanceSource':
        return cls(
            shot_id=str(data['shot_id']),
            source_id=str(data['source_id']),
            text=str(data['text']),
            at_s=None if data.get('at_s') is None else Decimal(str(data['at_s'])),
            end_s=None if data.get('end_s') is None else Decimal(str(data['end_s'])),
        )


@dataclass(frozen=True)
class ProtectedShot:
    shot_id: str
    shot_number: int
    start_s: Decimal
    end_s: Decimal
    first_frame: int
    last_frame: int
    camera_text: str
    cast_text: str
    composition_text: str
    changes_text: str
    visible_ids: tuple[str, ...] = ()
    approximate_ids: tuple[str, ...] = ()
    character_states: tuple[tuple[str, str], ...] = ()
    object_ids: tuple[str, ...] = ()
    positions: tuple[tuple[str, str], ...] = ()
    trace: tuple[tuple[str, str, tuple[str, ...]], ...] = ()

    def to_json(self) -> dict:
        return {
            'shot_id': self.shot_id,
            'shot_number': self.shot_number,
            'start_s': format_seconds(self.start_s),
            'end_s': format_seconds(self.end_s),
            'first_frame': self.first_frame,
            'last_frame': self.last_frame,
            'camera_text': self.camera_text,
            'cast_text': self.cast_text,
            'composition_text': self.composition_text,
            'changes_text': self.changes_text,
            'visible_ids': list(self.visible_ids),
            'approximate_ids': list(self.approximate_ids),
            'character_states': [list(item) for item in self.character_states],
            'object_ids': list(self.object_ids),
            'positions': [list(item) for item in self.positions],
            'trace': [[field_name, source, list(ids)] for field_name, source, ids in self.trace],
        }

    @classmethod
    def from_json(cls, data: dict) -> 'ProtectedShot':
        return cls(
            shot_id=str(data['shot_id']),
            shot_number=int(data['shot_number']),
            start_s=Decimal(str(data['start_s'])),
            end_s=Decimal(str(data['end_s'])),
            first_frame=int(data['first_frame']),
            last_frame=int(data['last_frame']),
            camera_text=str(data['camera_text']),
            cast_text=str(data['cast_text']),
            composition_text=str(data['composition_text']),
            changes_text=str(data['changes_text']),
            visible_ids=tuple(str(item) for item in data.get('visible_ids') or ()),
            approximate_ids=tuple(str(item) for item in data.get('approximate_ids') or ()),
            character_states=tuple((str(item[0]), str(item[1]))
                                   for item in data.get('character_states') or ()),
            object_ids=tuple(str(item) for item in data.get('object_ids') or ()),
            positions=tuple((str(item[0]), str(item[1])) for item in data.get('positions') or ()),
            trace=tuple((str(item[0]), str(item[1]), tuple(str(x) for x in item[2]))
                        for item in data.get('trace') or ()),
        )


@dataclass(frozen=True)
class DirectorPacket:
    schema: str
    registry_sha256: str
    rcs_sha256: str
    duration_s: Decimal
    fps: Decimal
    aspect: str
    world_text: str
    environment_text: str
    staging_summary: str
    subjects: tuple[SubjectBinding, ...]
    environment_subject_number: int
    environment_pictures: tuple[int, ...]
    shots: tuple[ProtectedShot, ...]
    speech: tuple[SpeechBinding, ...]
    performance_sources: tuple[PerformanceSource, ...]
    entities: tuple[tuple[str, str, str], ...] = ()
    soundscape_text: str = ''
    music_text: str = ''
    video_number: int = 1
    diagnostics: tuple[str, ...] = ()
    stats: tuple[tuple[str, int], ...] = ()
    trace: tuple[tuple[str, str, tuple[str, ...]], ...] = ()
    picture_delivery: dict | None = None

    def entity_map(self) -> dict[str, SubjectBinding]:
        return {subject.entity_id: subject for subject in self.subjects}

    def shot_map(self) -> dict[str, ProtectedShot]:
        return {shot.shot_id: shot for shot in self.shots}

    def sources_for(self, shot_id: str) -> tuple[PerformanceSource, ...]:
        return tuple(source for source in self.performance_sources if source.shot_id == shot_id)

    def speech_map(self) -> dict[str, SpeechBinding]:
        return {event.event_id: event for event in self.speech}

    def to_json(self) -> dict:
        return {
            'schema': self.schema,
            'registry_sha256': self.registry_sha256,
            'rcs_sha256': self.rcs_sha256,
            'duration_s': format_seconds(self.duration_s),
            'fps': format_seconds(self.fps),
            'aspect': self.aspect,
            'world_text': self.world_text,
            'environment_text': self.environment_text,
            'staging_summary': self.staging_summary,
            'subjects': [subject.to_json() for subject in self.subjects],
            'environment_subject_number': self.environment_subject_number,
            'environment_pictures': list(self.environment_pictures),
            'shots': [shot.to_json() for shot in self.shots],
            'speech': [event.to_json() for event in self.speech],
            'performance_sources': [source.to_json() for source in self.performance_sources],
            'entities': [list(item) for item in self.entities],
            'soundscape_text': self.soundscape_text,
            'music_text': self.music_text,
            'video_number': self.video_number,
            'diagnostics': list(self.diagnostics),
            'stats': [list(item) for item in self.stats],
            'trace': [[name, source, list(ids)] for name, source, ids in self.trace],
            **({'picture_delivery': self.picture_delivery} if self.picture_delivery else {}),
        }

    @classmethod
    def from_json(cls, data: dict) -> 'DirectorPacket':
        if data.get('schema') != PACKET_SCHEMA:
            raise DirectorError(f'unsupported director packet schema {data.get("schema")!r}; '
                                f'expected {PACKET_SCHEMA}')
        try:
            return cls(
                schema=PACKET_SCHEMA,
                registry_sha256=str(data['registry_sha256']),
                rcs_sha256=str(data['rcs_sha256']),
                duration_s=Decimal(str(data['duration_s'])),
                fps=Decimal(str(data['fps'])),
                aspect=str(data.get('aspect') or '16:9'),
                world_text=str(data['world_text']),
                environment_text=str(data.get('environment_text') or ''),
                staging_summary=str(data.get('staging_summary') or ''),
                subjects=tuple(SubjectBinding.from_json(item) for item in data['subjects']),
                environment_subject_number=int(data['environment_subject_number']),
                environment_pictures=tuple(int(item) for item in
                                           data.get('environment_pictures') or ()),
                shots=tuple(ProtectedShot.from_json(item) for item in data['shots']),
                speech=tuple(SpeechBinding.from_json(item) for item in data['speech']),
                performance_sources=tuple(PerformanceSource.from_json(item)
                                          for item in data['performance_sources']),
                entities=tuple((str(item[0]), str(item[1]), str(item[2]))
                               for item in data.get('entities') or ()),
                soundscape_text=str(data.get('soundscape_text') or ''),
                music_text=str(data.get('music_text') or ''),
                video_number=int(data.get('video_number') or 1),
                diagnostics=tuple(str(item) for item in data.get('diagnostics') or ()),
                stats=tuple((str(item[0]), int(item[1])) for item in data.get('stats') or ()),
                trace=tuple((str(item[0]), str(item[1]), tuple(str(x) for x in item[2]))
                            for item in data.get('trace') or ()),
                picture_delivery=data.get('picture_delivery'),
            )
        except (KeyError, TypeError, ValueError, InvalidOperation) as exc:
            raise DirectorError(f'director packet is malformed: {exc}') from exc


# --- envelope ----------------------------------------------------------------------------------------------------


def dump_packet(packet: DirectorPacket) -> str:
    """Canonical JSON envelope with the integrity digest of the packet body."""
    body = packet.to_json()
    return canonical_json({'schema': PACKET_SCHEMA, 'sha256': sha256_payload(body), 'packet': body})


def packet_id(packet: DirectorPacket) -> str:
    """The integrity digest the performance response must echo."""
    return sha256_payload(packet.to_json())


def load_packet(text: str) -> tuple[DirectorPacket, str]:
    """Parse a DIRECTOR_PACKET string and verify its integrity digest."""
    if not isinstance(text, str) or not text.strip():
        raise DirectorError('DIRECTOR_PACKET is empty')
    try:
        data = json.loads(text.lstrip('\ufeff'))
    except (TypeError, json.JSONDecodeError) as exc:
        raise DirectorError('DIRECTOR_PACKET is not valid JSON') from exc
    if not isinstance(data, dict):
        raise DirectorError('DIRECTOR_PACKET must be a JSON object')
    if data.get('schema') != PACKET_SCHEMA:
        raise DirectorError(f'unsupported director packet schema {data.get("schema")!r}')
    body = data.get('packet')
    if not isinstance(body, dict):
        raise DirectorError('DIRECTOR_PACKET has no packet body')
    declared = data.get('sha256')
    actual = sha256_payload(body)
    if declared != actual:
        raise DirectorError('DIRECTOR_PACKET checksum does not match its body; '
                            'the protected package was modified after Director Input')
    packet = DirectorPacket.from_json(body)
    return packet, actual


# --- validated performance ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PerformanceEvent:
    shot_id: str
    source_id: str
    actor_id: str | None
    kind: str
    text: str
    start_s: Decimal
    end_s: Decimal
    target_id: str | None = None
    speech_event_id: str | None = None

    @property
    def instant(self) -> bool:
        return self.start_s == self.end_s

    def to_json(self) -> dict:
        return {
            'shot_id': self.shot_id,
            'source_id': self.source_id,
            'actor_id': self.actor_id,
            'kind': self.kind,
            'text': self.text,
            'start_s': format_seconds(self.start_s),
            'end_s': format_seconds(self.end_s),
            'target_id': self.target_id,
            'speech_event_id': self.speech_event_id,
        }


@dataclass(frozen=True)
class ValidatedPerformance:
    schema: str
    packet_id: str
    events: tuple[PerformanceEvent, ...]
    soundscape: str | None
    music: str | None
    unresolved: tuple[str, ...]
    diagnostics: tuple[str, ...]
    source_coverage: tuple[tuple[str, int], ...]

    @property
    def complete(self) -> bool:
        return not self.unresolved and all(count for _, count in self.source_coverage)

    def events_for(self, shot_id: str) -> tuple[PerformanceEvent, ...]:
        return tuple(event for event in self.events if event.shot_id == shot_id)


# --- ASSEMBLER H3 headings ---------------------------------------------------------------------------------------

HEADINGS = (
    'subject_definitions',
    'summary',
    'retention_analysis',
    'detailed_description',
    'overall_soundscape',
    'non_diegetic_music',
)


def empty(value) -> bool:
    return value is None or not str(value).strip()
