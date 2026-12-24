"""Final Validation Gate and Mechanical Repair for a finished H3 prompt.

The DeepSeek Compiler writes the six-field prompt and the Corrector reviews it.
This module is the last programmatic layer before MiniMax H3.  It checks the
formal H3 document, the declared reference bindings and the speech contract
against the canonically resolved Director packet, repairs only errors that
follow unambiguously from that packet, and blocks the prompt when a critical
violation cannot be proved away.

The gate never writes artistic prose.  It copies protected values (Subject,
Picture, speaker, language, dialogue, interval, shot boundary, task type) from
the packet; every other byte of the model text is preserved.  A correct prompt
passes byte-identical, and running the repair over its own output changes
nothing.

The speech markup and voice numbering follow the existing project convention
(``semantic_v2/assembly.py`` and ``h3_compiler/candidate.py``): a voice ID is
assigned by the order of the first spoken event, never by the Subject number.

The deterministic ideas are adapted from the reviewed open projects: the section
and task-prefix normalization principles from OpenH3-IR (Apache-2.0, revision
fd031e1), the field/tag/reference checks from MiniMax H3 Prompt Rewriter (MIT,
revision e7a1a85), and Local Identity Binding from the H3 Prompt Composer.  No
third-party source is copied verbatim: the mechanisms are reimplemented against
SpatialDirector's canonical packet.  The unsafe heuristics named in the brief are
absent: no approximate dialogue matching by length, no blind speaker
renumbering, no fallback speaker, no guessed retention and no trimming of camera
or artistic text.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from collections import Counter
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
import json
import re

from .contracts import DirectorError, DirectorPacket, format_seconds
from .identity_normalizer import (IDENTITY_NORMALIZATION_SCHEMA, normalize_identities,
                                  validate_identity_bindings)

FINAL_VALIDATION_SCHEMA = 'spatialdirector.final_validation/1'

HEADINGS = (
    'subject_definitions',
    'summary',
    'retention_analysis',
    'detailed_description',
    'overall_soundscape',
    'non_diegetic_music',
)

TASK_TYPES = (
    'reference generation',
    'keyframe completion',
    'video editing',
    'video continuation',
    'audio reuse',
    'audio reference',
)

VISUAL_RETENTION = (
    'fully_preserved',
    'partially_preserved',
    'attribute_transfer',
    'weak_reference',
)
AUDIO_RETENTION = (
    'fully_copy',
    'partially_copy',
    'reference',
    'weak_reference',
)

PASS = 'PASS'
REPAIRED = 'REPAIRED'
FAIL = 'FAIL'
UNVERIFIED = 'UNVERIFIED'

# Where the canonical speech of the context came from.  ``STRUCTURED_IR`` is the
# active workflow: the protected typed events travel in the delivery spec, and the
# deterministic assembler writes every H3 sentence.  ``LEGACY_PROSE`` means the
# events had to be read from obligation prose; the old heuristics stay available
# only for that archived shape.
SPEECH_SOURCE_IR = 'STRUCTURED_IR'
SPEECH_SOURCE_PACKET = 'PACKET'
SPEECH_SOURCE_LEGACY = 'LEGACY_PROSE'

_HEADING = re.compile(r'^[ \t]*([A-Za-z][A-Za-z _\-]*?)[ \t]*:[ \t]*$')
_HEADING_ALIASES = {
    'subject definition': 'subject_definitions',
    'subject definitions': 'subject_definitions',
    'subject_definitions': 'subject_definitions',
    'summary': 'summary',
    'retention': 'retention_analysis',
    'retention analysis': 'retention_analysis',
    'retention_analysis': 'retention_analysis',
    'detailed description': 'detailed_description',
    'detailed_description': 'detailed_description',
    'overall soundscape': 'overall_soundscape',
    'overall_soundscape': 'overall_soundscape',
    'non diegetic music': 'non_diegetic_music',
    'non-diegetic music': 'non_diegetic_music',
    'non_diegetic_music': 'non_diegetic_music',
}
_SHOT = re.compile(r'\[Shot\s+(\d+)\]')
_CANONICAL_SPEECH_HEAD = re.compile(
    r'[ \t]*,?[ \t]*<Subject\s+\d+>[^\n]{0,200}?\(\s*S\d+\s*\)[ \t]*,[ \t]*'
    r'begins speaking\b')
_TIME = re.compile(r'(?<!\d)(\d{1,2}):(\d{2})\.(\d{3})(?!\d)')
_SUBJECT = re.compile(r'<Subject\s+(\d+)>')
_PICTURE = re.compile(r'<Picture\s+(\d+)>')
_VIDEO = re.compile(r'<Video\s+(\d+)>')
_AUDIO = re.compile(r'<Audio\s+(\d+)>')
_VOICE = re.compile(r'\(\s*(S\d+(?:\s*,\s*S\d+)*)\s*\)')
_DIALOGUE = re.compile(r'<d>(?P<body>.*?)</d>', re.S)
_FENCE_LINE = re.compile(r'^\s*```[A-Za-z]*\s*$')
_MARKDOWN_HEADING = re.compile(r'^\s{0,3}#{1,6}\s+')
_MARKDOWN_RULE = re.compile(r'^\s*(?:---+|\*\*\*+|___+)\s*$')
_BOLD = re.compile(r'\*\*')
_INTERNAL_RECORD = re.compile(r'\bR\d{3}\b')
_INTERNAL_FACT = re.compile(r'\bf_\d{4}\b')
_INTERNAL_OBLIGATION = re.compile(r'\bO\d{3}\s*\|')
_PLACEHOLDER = re.compile(r'\{\{SD:')

_IDENTITY_QUOTED = re.compile(r'^"(?P<label>[^"]+)" is ')
_IDENTITY_CHUNK = re.compile(r'(?P<id>[A-Za-z0-9_\-]+)="(?P<label>[^"]*)"')
_REFERENCE_ENVIRONMENT = re.compile(
    r'^Environment:[ \t]*(?:(?:"(?P<label>[^"]+)"|(?P<bare_label>[^<;,]+?))[ \t]+is[ \t]+)?'
    r'<Subject[ \t]+(?P<subject>\d+)>')


def _environment_binding(requirement: str):
    """Read environment Subject/Pictures from the explicit Environment obligation.

    The obligation is authoritative only for the values it actually names; a
    missing Subject or Picture is never invented from the prompt or another
    reference row.
    """
    head = (requirement or '').split(';', 1)[0]
    subject = None
    label = None
    found = _REFERENCE_ENVIRONMENT.match(head)
    if found is not None:
        subject = int(found.group('subject'))
        label = (found.group('label') or found.groupdict().get('bare_label') or '').strip() or None
    else:
        subject_match = re.search(r'<Subject[ \t]+(\d+)>', head)
        if subject_match is not None:
            subject = int(subject_match.group(1))
        label_match = re.match(
            r'^Environment:[ \t]*(?:"([^"]+)"|([^<;,]+?))[ \t]+is\b', head)
        if label_match is not None:
            label = (label_match.group(1) or label_match.group(2) or '').strip() or None
    pictures = {int(item) for item in _PICTURE.findall(requirement or '')}
    return subject, label, pictures
_REFERENCE_VIDEO = re.compile(r'structural video <Video (?P<video>\d+)>')
_REFERENCE_OBJECT = re.compile(
    r'^\w+ "(?P<label>[^"]+)" \((?P<id>[^)]+)\) is <Picture (?P<picture>\d+)>')
_SPEECH_REQUIREMENT = re.compile(
    r'^(?P<event>\S+): "(?P<name>[^"]+)"(?: \([^)]*\))? speaks \[(?P<language>[^\]]*)\] '
    r'"(?P<text>.*?)" from (?P<start>\d+(?:\.\d+)?) to (?P<end>\d+(?:\.\d+)?) s'
    r'(?P<tail>.*)$')
_SPEECH_ADDRESSEE = re.compile(
    r'^ to "(?P<label>[^"]+)" \((?P<body>[^)]*)\)')
_SHOT_REQUIREMENT = re.compile(
    r'^(?P<shot>\S+) = (?P<start>\d+(?:\.\d+)?)–(?P<end>\d+(?:\.\d+)?) s, '
    r'frames (?P<first>\d+)–(?P<last>\d+);')
_RETENTION_LINE = re.compile(
    r'^\s*(?P<kind><Subject|<Video|<Audio)\s+(?P<number>\d+)>[^:\n]*:\s*'
    r'(?P<value>[a-z_]+)')
_SPEECH_END_STATEMENT = re.compile(
    r'\b(?:ends?\s+at|falls?\s+silent|goes?\s+silent|stops?\s+speaking|'
    r'no\s+further\s+speech|silent\s+after)\b', re.I)
_SENTENCE_END = re.compile(r'[.!?](?=\s|$)')
_QUOTE_WRAP = ('"', "'", '“', '”', '‘', '’')


class FinalPromptError(DirectorError):
    """The finished prompt cannot be passed to MiniMax H3 without guessing."""


# --- canonical context --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CanonicalSubject:
    entity_id: str
    label: str
    subject_number: int
    picture_number: int | None = None


@dataclass(frozen=True)
class CanonicalSpeech:
    event_id: str
    actor_id: str
    actor_label: str
    subject_number: int | None
    picture_number: int | None
    language: str
    text: str
    start_s: Decimal
    end_s: Decimal
    addressee_id: str | None = None
    addressee_label: str | None = None
    addressee_number: int | None = None
    addressee_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class CanonicalShot:
    shot_id: str
    number: int
    start_s: Decimal
    end_s: Decimal


@dataclass(frozen=True)
class PromptContext:
    source: str
    subjects: tuple[CanonicalSubject, ...] = ()
    speech: tuple[CanonicalSpeech, ...] = ()
    shots: tuple[CanonicalShot, ...] = ()
    duration_s: Decimal | None = None
    video_number: int | None = None
    environment_subject_number: int | None = None
    environment_pictures: tuple[int, ...] = ()
    labels: tuple[tuple[str, str], ...] = ()
    pictures: tuple[int, ...] = ()
    complete: bool = True
    missing: tuple[str, ...] = ()
    delivery_spec_json: str = ''
    speech_source: str = SPEECH_SOURCE_LEGACY

    @property
    def deterministic_speech(self) -> bool:
        """True when the protected typed speech IR drives the speech assembly."""
        return self.speech_source == SPEECH_SOURCE_IR

    def subject_map(self) -> dict[int, CanonicalSubject]:
        return {item.subject_number: item for item in self.subjects}

    def subject_for_entity(self, entity_id: str) -> CanonicalSubject | None:
        for item in self.subjects:
            if item.entity_id == entity_id:
                return item
        return None

    def entity_label(self, entity_id: str) -> str | None:
        return dict(self.labels).get(entity_id)

    def character_labels(self) -> dict[str, int]:
        """label -> Subject number for every declared character."""
        found = {}
        for subject in self.subjects:
            found[subject.label] = subject.subject_number
        return found

    def voice_numbers(self) -> dict[str, int]:
        """actor id -> voice number, by the order of the first spoken event."""
        ordered = sorted(enumerate(self.speech),
                         key=lambda item: (item[1].start_s, item[0]))
        voices: dict[str, int] = {}
        for _, event in ordered:
            if event.actor_id not in voices:
                voices[event.actor_id] = len(voices) + 1
        return voices

    def voice_for_label(self, label: str) -> int | None:
        for subject in self.subjects:
            if subject.label == label:
                return self.voice_numbers().get(subject.entity_id)
        return None

    def shot_for_time(self, value: Decimal) -> CanonicalShot | None:
        for shot in self.shots:
            if shot.start_s <= value < shot.end_s:
                return shot
        return self.shots[-1] if self.shots and value == self.shots[-1].end_s else None


def _audio_assignment(context):
    """The protected Audio assignment of the delivery contract, if one is declared."""
    raw = getattr(context, 'delivery_spec_json', '')
    if not raw:
        return None
    try:
        spec = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return None
    transport = spec.get('transport') if isinstance(spec, dict) else None
    if not isinstance(transport, dict):
        return None
    audio = transport.get('audio')
    if not audio:
        return None
    try:
        return tuple(int(item) for item in audio)
    except (TypeError, ValueError):
        return None


def _decimal(value) -> Decimal | None:
    try:
        number = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return number if number.is_finite() else None


def _generic_context(packet, source: str) -> PromptContext:
    subjects = tuple(CanonicalSubject(item.entity_id, item.label, int(item.subject_number),
                                      None if item.picture_number is None
                                      else int(item.picture_number))
                     for item in packet.subjects)
    subject_for = {item.entity_id: item for item in subjects}
    labels = {entity_id: label for entity_id, label, _ in getattr(packet, 'entities', ())}
    labels.update({item.entity_id: item.label for item in subjects})
    speech = []
    for event in packet.speech:
        subject = subject_for.get(event.actor_id)
        addressee = subject_for.get(event.addressee) if event.addressee else None
        speech.append(CanonicalSpeech(
            event_id=str(event.event_id), actor_id=str(event.actor_id),
            actor_label=subject.label if subject else labels.get(event.actor_id, event.actor_id),
            subject_number=subject.subject_number if subject else None,
            picture_number=subject.picture_number if subject else None,
            language=str(event.language), text=str(event.text),
            start_s=Decimal(str(event.start_s)), end_s=Decimal(str(event.end_s)),
            addressee_id=event.addressee,
            addressee_label=addressee.label if addressee else None,
            addressee_number=addressee.subject_number if addressee else None,
            addressee_ids=event.addressee_ids))
    shots = tuple(CanonicalShot(str(shot.shot_id), int(shot.shot_number),
                                Decimal(str(shot.start_s)), Decimal(str(shot.end_s)))
                  for shot in sorted(packet.shots, key=lambda item: item.shot_number))
    pictures = {item.picture_number for item in subjects if item.picture_number is not None}
    pictures.update(int(item) for item in getattr(packet, 'environment_pictures', ()))
    # The resolved world text names the Pictures that belong to the scene.  They are
    # read, not invented: the previs manifest is not re-derived here.
    for field in ('world_text', 'environment_text', 'cast_text'):
        value = getattr(packet, field, '')
        if isinstance(value, str):
            pictures.update(int(item) for item in re.findall(r'<Picture\s+(\d+)>', value))
    for shot in getattr(packet, 'shots', ()):
        for field in ('cast_text', 'composition_text', 'camera_text'):
            value = getattr(shot, field, '')
            if isinstance(value, str):
                pictures.update(int(item) for item in re.findall(r'<Picture\s+(\d+)>', value))
    return PromptContext(
        source=source, subjects=subjects, speech=tuple(speech), shots=shots,
        duration_s=Decimal(str(packet.duration_s)),
        video_number=int(getattr(packet, 'video_number', 0) or 0) or None,
        environment_subject_number=int(getattr(packet, 'environment_subject_number', 0) or 0)
        or None,
        environment_pictures=tuple(sorted(int(item)
                                          for item in getattr(packet, 'environment_pictures', ()))),
        labels=tuple(sorted(labels.items())), pictures=tuple(sorted(pictures)),
        speech_source=SPEECH_SOURCE_PACKET)


def context_from_director_packet(packet: DirectorPacket) -> PromptContext:
    return _generic_context(packet, 'director_packet')


def context_from_protected_packet(packet) -> PromptContext:
    return _generic_context(packet, 'protected_packet')


def context_from_contract(contract) -> PromptContext:
    """Canonical context from the Semantic Fact Contract obligations.

    The contract does not carry the registry, so the obligated values are read
    from the programmatically generated obligation records.  A record that does
    not match its own canonical format is reported as missing instead of being
    guessed; the affected checks then return UNVERIFIED.
    """
    missing: list[str] = []
    subjects: dict[int, CanonicalSubject] = {}
    labels: dict[str, str] = {}
    pictures: set[int] = set()
    duration = _decimal(getattr(contract, 'duration_s', None))
    video_number = None
    environment_subject = None
    environment_pictures: set[int] = set()

    for obligation in contract.obligations:
        requirement = obligation.requirement or ''
        category = obligation.category
        if requirement.startswith('Environment:'):
            env_subject, env_label, env_pictures = _environment_binding(requirement)
            if env_subject is not None:
                environment_subject = env_subject
                if env_label:
                    labels.setdefault(f'env_{env_subject}', env_label)
            environment_pictures.update(env_pictures)
        if category == 'IDENTITY' and obligation.entity_ids and obligation.subject_number \
                and obligation.shot_id is None:
            found = _IDENTITY_QUOTED.match(requirement)
            if found is None:
                missing.append(f'{obligation.obligation_id}: character identity record is not '
                               'machine-readable')
                continue
            subject = CanonicalSubject(
                entity_id=obligation.entity_ids[0], label=found.group('label'),
                subject_number=int(obligation.subject_number),
                picture_number=(None if obligation.picture_number is None
                                else int(obligation.picture_number)))
            subjects[subject.subject_number] = subject
            labels[subject.entity_id] = subject.label
            if subject.picture_number is not None:
                pictures.add(subject.picture_number)
        elif category == 'IDENTITY' and obligation.shot_id is None:
            for match in _IDENTITY_CHUNK.finditer(requirement):
                labels.setdefault(match.group('id'), match.group('label'))
        elif category == 'REFERENCE_BINDING':
            video = _REFERENCE_VIDEO.search(requirement)
            if video is not None:
                video_number = int(video.group('video'))
            entity = _REFERENCE_OBJECT.match(requirement)
            if entity is not None:
                labels.setdefault(entity.group('id'), entity.group('label'))
                pictures.add(int(entity.group('picture')))
            if obligation.picture_number is not None:
                pictures.add(int(obligation.picture_number))

    pictures.update(environment_pictures)
    delivery_spec_json = getattr(contract, 'delivery_spec_json', '')
    # Membership of physically DECLARED transport and semantic ownership are
    # separate checks. Never reconstruct declared media membership from prose.
    if delivery_spec_json:
        declared = json.loads(delivery_spec_json)['transport']['pictures']
        if declared is not None:
            if (not isinstance(declared, list) or
                    any(type(n) is not int or not 1 <= n <= 9 for n in declared) or
                    len(set(declared)) != len(declared)):
                raise FinalPromptError('REFERENCE_TRANSPORT_INVALID: invalid Picture declaration')
            absent = pictures - set(declared)
            if absent:
                raise FinalPromptError(
                    'PICTURE_TRANSPORT_CONFLICT: source bindings not declared in transport: '
                    + ', '.join(map(str, sorted(absent))))
            pictures = set(declared)

    speech = []
    speech_source = SPEECH_SOURCE_LEGACY
    typed = None
    if delivery_spec_json:
        from .speech_ir import is_typed_speech_spec
        candidate = json.loads(delivery_spec_json)
        if is_typed_speech_spec(candidate):
            typed = candidate
    if typed is not None:
        # The active workflow: the protected typed events are authoritative.  The
        # obligation prose is not consulted for a single spoken value.
        from .speech_ir import deserialize_typed_speech
        known = tuple(subjects[number] for number in sorted(subjects))
        speech = list(deserialize_typed_speech(
            typed.get('speech_events') or (), known, duration_s=duration))
        speech_source = SPEECH_SOURCE_IR
        if not typed.get('speech_complete', True):
            missing.append('the protected speech contract is marked incomplete')
    else:
        # Explicit legacy compatibility only: archived contracts that carry no typed
        # speech IR still have their programmatic obligation records read.
        for obligation in contract.obligations:
            if obligation.category != 'SPEECH':
                continue
            found = _SPEECH_REQUIREMENT.match(obligation.requirement or '')
            if found is None:
                missing.append(f'{obligation.obligation_id}: speech record is not machine-readable')
                continue
            actor_id = obligation.entity_ids[0] if obligation.entity_ids else None
            if actor_id is None:
                missing.append(f'{obligation.obligation_id}: speech record names no actor')
                continue
            start = _decimal(found.group('start'))
            end = _decimal(found.group('end'))
            if start is None or end is None:
                missing.append(f'{obligation.obligation_id}: speech interval is not readable')
                continue
            addressee_id = None
            addressee_label = None
            addressee_number = None
            tail = found.group('tail') or ''
            address = _SPEECH_ADDRESSEE.match(tail)
            if address is not None:
                addressee_label = address.group('label')
                addressee_id = address.group('body').split(',', 1)[0].strip() or None
                subject = re.search(r'<Subject (\d+)>', address.group('body'))
                if subject is not None:
                    addressee_number = int(subject.group(1))
            speech.append(CanonicalSpeech(
                event_id=found.group('event'), actor_id=actor_id,
                actor_label=found.group('name'),
                subject_number=(None if obligation.subject_number is None
                                else int(obligation.subject_number)),
                picture_number=(None if obligation.picture_number is None
                                else int(obligation.picture_number)),
                language=found.group('language'), text=found.group('text'),
                start_s=start, end_s=end,
                addressee_id=addressee_id, addressee_label=addressee_label,
                addressee_number=addressee_number))

    shots: list[CanonicalShot] = []
    seen: set[str] = set()
    for obligation in contract.obligations:
        if obligation.category != 'TEMPORAL_CHANGE' or not obligation.shot_id:
            continue
        if obligation.shot_id in seen:
            continue
        found = _SHOT_REQUIREMENT.match(obligation.requirement or '')
        if found is None or found.group('shot') != obligation.shot_id:
            continue
        start = _decimal(found.group('start'))
        end = _decimal(found.group('end'))
        if start is None or end is None:
            continue
        seen.add(obligation.shot_id)
        shots.append(CanonicalShot(obligation.shot_id, len(shots) + 1, start, end))

    if not subjects and not any(item.subject_number for item in speech):
        missing.append('the contract declares no Subject binding')
    if not shots:
        missing.append('the contract declares no readable shot boundary')
    if typed is None and contract.obligations \
            and any(item.category == 'SPEECH' for item in contract.obligations) and not speech:
        missing.append('speech obligations exist but none could be read')

    ordered_speech = tuple(sorted(speech, key=lambda item: (item.start_s, item.event_id)))
    return PromptContext(
        source='semantic_contract',
        subjects=tuple(subjects[number] for number in sorted(subjects)),
        speech=ordered_speech,
        shots=tuple(shots),
        duration_s=duration,
        video_number=video_number,
        environment_subject_number=environment_subject,
        environment_pictures=tuple(sorted(environment_pictures)),
        labels=tuple(sorted(labels.items())),
        pictures=tuple(sorted(pictures)),
        complete=not missing,
        missing=tuple(dict.fromkeys(missing)),
        delivery_spec_json=getattr(contract, 'delivery_spec_json', ''),
        speech_source=speech_source)


def prompt_context(packet) -> PromptContext:
    """One canonical context for any Director packet or contract already loaded."""
    if isinstance(packet, PromptContext):
        return packet
    if hasattr(packet, 'obligations') and hasattr(packet, 'contract_sha256'):
        return context_from_contract(packet)
    if hasattr(packet, 'fragments'):
        return context_from_protected_packet(packet)
    if hasattr(packet, 'subjects') and hasattr(packet, 'speech') and hasattr(packet, 'shots'):
        return context_from_director_packet(packet)
    raise FinalPromptError('the packet type is not supported by the final validation gate')


# --- report -------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Finding:
    code: str
    severity: str
    detail: str
    section: str | None = None
    shot: int | None = None

    @property
    def critical(self) -> bool:
        return self.severity == 'critical'

    def to_json(self) -> dict:
        return {'code': self.code, 'severity': self.severity, 'detail': self.detail,
                'section': self.section, 'shot': self.shot}


@dataclass(frozen=True)
class FinalPromptReport:
    status: str
    findings: tuple[Finding, ...] = ()
    repairs: tuple[Finding, ...] = ()
    checks: tuple[tuple[str, str], ...] = ()
    notes: tuple[str, ...] = ()
    unverified: tuple[str, ...] = ()
    context_source: str = ''
    context_complete: bool = True
    words: int = 0
    identity_normalization: dict | None = None

    @property
    def has_critical(self) -> bool:
        return any(item.critical for item in self.findings)

    def to_json(self) -> dict:
        return {
            'schema': FINAL_VALIDATION_SCHEMA,
            'status': self.status,
            'context_source': self.context_source,
            'context_complete': self.context_complete,
            'checks': {name: value for name, value in self.checks},
            'findings': [item.to_json() for item in self.findings],
            'repairs': [item.to_json() for item in self.repairs],
            'notes': list(self.notes),
            'unverified': list(self.unverified),
            'words': self.words,
            'identity_normalization': (
                self.identity_normalization if self.identity_normalization is not None
                else {'schema': IDENTITY_NORMALIZATION_SCHEMA, 'status': 'PASS',
                      'repairs': [], 'unresolved': []}),
            'scope': 'formal H3 syntax, declared bindings and speech contract; not a proof that '
                     'free artistic prose is spatially correct',
        }


class _Findings:
    def __init__(self):
        self.items: list[Finding] = []
        self.notes: list[str] = []
        self.unverified: list[str] = []

    def critical(self, code, detail, section=None, shot=None):
        self.items.append(Finding(code, 'critical', detail, section, shot))

    def repairable(self, code, detail, section=None, shot=None):
        self.items.append(Finding(code, 'repair', detail, section, shot))

    def note(self, text):
        if text not in self.notes:
            self.notes.append(text)

    def unknown(self, text):
        if text not in self.unverified:
            self.unverified.append(text)


# --- document structure -------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Document:
    separator: str
    lines: tuple[str, ...]
    headings: tuple[tuple[int, str], ...]      # (line index, canonical heading)
    aliases: tuple[tuple[int, str], ...]       # (line index, canonical heading)
    preamble: int                               # line index of the first heading


def _heading_key(line: str) -> str | None:
    match = _HEADING.match(line)
    if match is None:
        return None
    raw = ' '.join(match.group(1).split()).lower()
    return _HEADING_ALIASES.get(raw)


def _document(text: str) -> _Document:
    separator = '\r\n' if '\r\n' in text else '\n'
    lines = text.split(separator)
    headings = []
    aliases = []
    for index, line in enumerate(lines):
        key = _heading_key(line)
        if key is None:
            continue
        if line.strip() == f'{key}:':
            headings.append((index, key))
        else:
            aliases.append((index, key))
    preamble = headings[0][0] if headings else 0
    return _Document(separator, tuple(lines), tuple(headings), tuple(aliases), preamble)


def _sections(document: _Document) -> dict[str, tuple[int, int]]:
    """heading name -> (body first line, body last line + 1) in the line list."""
    body: dict[str, tuple[int, int]] = {}
    for position, (index, name) in enumerate(document.headings):
        end = (document.headings[position + 1][0]
               if position + 1 < len(document.headings) else len(document.lines))
        body[name] = (index + 1, end)
    return body


def _section_text(document: _Document, name: str) -> str:
    body = _sections(document).get(name)
    if body is None:
        return ''
    return document.separator.join(document.lines[body[0]:body[1]]).strip()


def _check_structure(document: _Document, findings: _Findings) -> bool:
    names = [name for _, name in document.headings]
    if not names:
        findings.critical('STRUCTURE_NO_HEADINGS',
                          'none of the six required H3 fields was found as a top-level line')
        return False
    order = True
    expected = 0
    for index, name in document.headings:
        if expected < len(HEADINGS) and name == HEADINGS[expected]:
            expected += 1
        else:
            order = False
        if names.count(name) > 1:
            findings.critical('STRUCTURE_DUPLICATE_HEADING',
                              f'{name}: must appear exactly once', section=name)
    missing = [name for name in HEADINGS if name not in names]
    for name in missing:
        findings.critical('STRUCTURE_MISSING_HEADING', f'the field {name}: is missing',
                          section=name)
    if not order and not missing and len(names) == len(HEADINGS):
        findings.critical('STRUCTURE_ORDER',
                          'the six fields are not in the official order: ' + ', '.join(HEADINGS))
        order = False
    if document.aliases:
        for index, name in document.aliases:
            findings.repairable('STRUCTURE_HEADING_ALIAS',
                                f'field heading {document.lines[index].strip()!r} is rewritten as '
                                f'{name}:', section=name)
    sections = _sections(document)
    for name in HEADINGS:
        if name not in sections:
            continue
        body = _section_text(document, name)
        if not body:
            findings.critical('STRUCTURE_EMPTY_SECTION', f'{name}: has no content', section=name)
        if name != 'detailed_description' and '```' in body:
            findings.critical('STRUCTURE_CODE_FENCE', f'{name}: contains a code fence',
                              section=name)
    return order


# --- shared helpers -----------------------------------------------------------------------------------------------


def _normalise_space(text: str) -> str:
    return ' '.join(str(text or '').split())


def _normalise_dialogue(text: str) -> str:
    value = _normalise_space(text)
    while len(value) > 1 and value[0] in _QUOTE_WRAP and value[-1] in _QUOTE_WRAP:
        value = value[1:-1].strip()
    return value


def _language(value: str | None) -> str:
    return _normalise_space(value or '').strip()


def _seconds_from_match(match) -> Decimal:
    groups = match.groupdict()
    if groups.get('time'):
        minutes, rest = groups['time'].split(':')
        seconds, milliseconds = rest.split('.')
        return (Decimal(minutes) * 60 + Decimal(seconds) +
                Decimal(milliseconds) / 1000)
    return Decimal(int(match.group(1))) * 60 + Decimal(int(match.group(2))) + \
        Decimal(int(match.group(3))) / 1000


def _mmss(value: Decimal) -> str:
    value = Decimal(value)
    minutes = int(value // 60)
    seconds = value - Decimal(minutes * 60)
    return f'{minutes:02d}:{seconds:06.3f}'


def _leading_timecode(text: str):
    """A timecode written immediately after a shot label.

    A canonical speech block also opens with ``At MM:SS.mmm,``.  It is recognised by
    its own generated shape (speaker identity, voice tag, ``begins speaking``), so
    the montage checks never read a protected speech start as a cut time and an
    ordinary leading timecode is still reported exactly as before.
    """
    match = re.match(r'\s*\[Shot\s+\d+\]', text)
    offset = match.end() if match is not None else 0
    found = re.match(r'\s*(?:At\s+)?(?P<time>\d{2}:\d{2}\.\d{3})(?!\d)', text[offset:])
    if found is not None:
        if _CANONICAL_SPEECH_HEAD.match(text[offset + found.end():]):
            return None
        return (_seconds_from_match(found), offset + found.start('time'),
                offset + found.end('time'))
    return None


def _cut_timecode(text: str):
    """The cut time that belongs to a shot label, not a time inside the shot prose."""
    leading = _leading_timecode(text)
    if leading is not None:
        return leading
    match = re.match(r'\s*\[Shot\s+\d+\]', text)
    offset = match.end() if match is not None else 0
    head = text[offset:offset + 90]
    if not re.search(r'\b(?:cut|cuts|cutting|transition|transitions|switch|switches|'
                     r'change|changes)\b', head, re.I):
        return None
    if re.search(r'[.!?]\s', head[:60]):
        return None
    found = re.search(r'\b(?:at|by)\s+(?P<time>\d{2}:\d{2}\.\d{3})(?!\d)', head, re.I)
    if found is not None:
        return (_seconds_from_match(found), offset + found.start('time'),
                offset + found.end('time'))
    return None


def _voice_numbers(text: str) -> list[int]:
    found = []
    for match in _VOICE.finditer(text):
        for token in match.group(1).split(','):
            token = token.strip()
            if token.startswith('S') and token[1:].isdigit():
                found.append(int(token[1:]))
    return found


def _label_pattern(context: PromptContext):
    labels = sorted({subject.label for subject in context.subjects
                     if subject.label and len(subject.label) > 1},
                    key=len, reverse=True)
    if not labels:
        return None
    return re.compile(r'(?<![\w-])(?:' + '|'.join(re.escape(item) for item in labels) +
                      r')(?![\w-])')


def _mentions(text: str, context: PromptContext):
    """Ordered mentions in a text window: (start, end, kind, value, raw)."""
    found = []
    for match in _SUBJECT.finditer(text):
        found.append((match.start(), match.end(), 'subject', int(match.group(1)),
                      match.group(0)))
    for match in _PICTURE.finditer(text):
        found.append((match.start(), match.end(), 'picture', int(match.group(1)),
                      match.group(0)))
    pattern = _label_pattern(context)
    if pattern is not None:
        subjects = context.character_labels()
        for match in pattern.finditer(text):
            label = match.group(0)
            if label in subjects:
                found.append((match.start(), match.end(), 'name', label, label))
    found.sort(key=lambda item: (item[0], item[1]))
    return found


def _owner(mentions, position: int):
    owner = None
    for mention in mentions:
        if mention[1] <= position:
            owner = mention
        else:
            break
    return owner


def _sentence_start(text: str, position: int) -> int:
    """Start of the sentence that contains ``position``, ignoring text inside <d>."""
    depth = 0
    inside = False
    start = 0
    index = 0
    while index < position:
        if text.startswith('<d>', index):
            inside = True
            depth += 1
            index += 3
            continue
        if text.startswith('</d>', index):
            depth = max(0, depth - 1)
            inside = depth > 0
            index += 4
            continue
        if not inside and text[index] in '.!?':
            if index + 1 >= len(text) or text[index + 1].isspace():
                start = index + 1
        index += 1
    return start


_TIME_END_PREFIX = re.compile(
    r'(?:\b(?:to|until|till|through|thru|and)\s+'
    r'|\bends?\s+(?:at\s+)?|\bend(?:s|ing)?\s+at\s+|'
    r'\bfinish(?:es|ing)?\s+at\s+|(?:–|—|-)\s*)$', re.I)
_TIME_START_PREFIX = re.compile(
    r'(?:\bfrom\s+|\b(?:starts?|starting|begins?|beginning)\s+(?:at\s+)?|\bat\s+)$',
    re.I)


def _time_role(window: str, match) -> str:
    """Classify a timecode by the short phrase that introduces it.

    ``from X to Y``, ``X–Y``, ``ends at Y`` and ``between X and Y`` all place a
    time after the spoken line begins.  Reading the last timecode as the start
    is the defect this classification prevents.
    """
    prefix = window[max(0, match.start() - 40):match.start()]
    if _TIME_END_PREFIX.search(prefix):
        return 'end'
    if _TIME_START_PREFIX.search(prefix):
        return 'start'
    return 'neutral'


def _speech_time_markers(window: str):
    """Return ``(start, start_ambiguous, end, end_ambiguous)`` for one window.

    Each marker is ``(seconds, span_start, span_end)``.  Two start-like times or
    two end-like times are ambiguous and are reported, never silently picked.
    """
    found = []
    for match in _TIME.finditer(window):
        found.append((_seconds_from_match(match), match.start(), match.end(),
                      _time_role(window, match)))
    starts = [item for item in found if item[3] == 'start']
    ends = [item for item in found if item[3] == 'end']
    start = None
    start_ambiguous = False
    if len(starts) == 1:
        start = starts[0][:3]
    elif len(starts) > 1:
        start_ambiguous = True
    else:
        candidates = [item for item in found if item[3] != 'end']
        if len(candidates) == 1:
            start = candidates[0][:3]
        elif len(candidates) > 1:
            start_ambiguous = True
    end = ends[0][:3] if len(ends) == 1 else None
    return start, start_ambiguous, end, len(ends) > 1


def _shot_spans(body: str):
    matches = list(_SHOT.finditer(body))
    spans = []
    for position, match in enumerate(matches):
        end = matches[position + 1].start() if position + 1 < len(matches) else len(body)
        spans.append((int(match.group(1)), match.start(), end))
    return spans


def _shot_bounds(context: PromptContext, number: int) -> CanonicalShot | None:
    for shot in context.shots:
        if shot.number == number:
            return shot
    return None


# --- checks -------------------------------------------------------------------------------------------------------


def _check_wrapper(text: str, findings: _Findings) -> None:
    stripped = text.lstrip('\ufeff')
    if stripped != text:
        findings.repairable('DOCUMENT_BOM', 'a byte-order mark precedes the document')
    if any(_FENCE_LINE.match(line) for line in text.splitlines()):
        findings.repairable('DOCUMENT_FENCE', 'a Markdown code fence wraps the document')
    if _PLACEHOLDER.search(text):
        findings.critical('DOCUMENT_PLACEHOLDER', 'a protected placeholder is still present')
    for match in _INTERNAL_RECORD.finditer(text):
        findings.critical('DOCUMENT_INTERNAL_ID',
                          f'internal record id {match.group(0)} leaked into the prompt')
    for match in _INTERNAL_FACT.finditer(text):
        findings.critical('DOCUMENT_INTERNAL_ID',
                          f'internal fact id {match.group(0)} leaked into the prompt')
    if _INTERNAL_OBLIGATION.search(text):
        findings.critical('DOCUMENT_INTERNAL_ID', 'an obligation line leaked into the prompt')
    for line in text.splitlines():
        if _MARKDOWN_HEADING.match(line) or _MARKDOWN_RULE.match(line):
            findings.repairable('DOCUMENT_MARKDOWN', 'Markdown decoration is not part of H3')
        if _BOLD.search(line):
            findings.repairable('DOCUMENT_MARKDOWN', 'bold Markdown markers are not part of H3')
    if stripped.lstrip().startswith('{'):
        findings.critical('DOCUMENT_JSON', 'the prompt looks like JSON, not an H3 document')


def _check_subject_definitions(context: PromptContext, body: str, findings: _Findings):
    declared: set[int] = set()
    subject = {item.subject_number: item for item in context.subjects}
    allowed = set(subject) | ({context.environment_subject_number}
                              if context.environment_subject_number else set())
    if not body:
        return declared
    for number in {int(item) for item in _SUBJECT.findall(body)}:
        declared.add(number)
        if allowed and number not in allowed:
            findings.critical('REFERENCE_UNKNOWN_SUBJECT',
                              f'<Subject {number}> is not assigned by the Director packet',
                              section='subject_definitions')
    for number in {int(item) for item in _PICTURE.findall(body)}:
        if context.pictures and number not in context.pictures:
            findings.critical('REFERENCE_UNKNOWN_PICTURE',
                              f'<Picture {number}> is not assigned by the Director packet',
                              section='subject_definitions')
    for number in {int(item) for item in _VIDEO.findall(body)}:
        if context.video_number is not None and number != context.video_number:
            findings.critical('REFERENCE_UNKNOWN_VIDEO',
                              f'<Video {number}> is not the assigned structural video',
                              section='subject_definitions')
    # Subject / name / Picture owner consistency is checked by the canonical
    # identity normalizer. It parses only each declaration header, never an
    # arbitrary name mentioned later in the same paragraph.
    return declared


def _check_task_type(context: PromptContext, summary: str, findings: _Findings) -> None:
    match = re.match(r'^\s*\[(?P<body>[^\]]*)\]', summary or '')
    if match is None:
        findings.repairable('TASK_TYPE_MISSING', 'summary: does not open with a task-type bracket',
                            section='summary')
        return
    declared = [item.strip().lower() for item in match.group('body').split('+')]
    allowed = set(TASK_TYPES)
    for item in declared:
        if item not in allowed:
            findings.critical('TASK_TYPE_UNKNOWN', f'unknown H3 task type {item!r}',
                              section='summary')
            continue
        if item in ('audio reuse', 'audio reference') and '<Audio' not in summary:
            assigned = _audio_assignment(context)
            if item == 'audio reference' and assigned:
                pass          # the protected contract assigns the voice reference
            else:
                findings.critical('TASK_TYPE_UNASSIGNED_REFERENCE',
                                  f'task type {item!r} needs an assigned <Audio N> reference',
                                  section='summary')
        if item in ('video editing', 'video continuation') and context.video_number is None:
            findings.critical('TASK_TYPE_UNASSIGNED_REFERENCE',
                              f'task type {item!r} needs an assigned <Video N> reference',
                              section='summary')
        if item == 'keyframe completion' and not context.pictures:
            findings.critical('TASK_TYPE_UNASSIGNED_REFERENCE',
                              'task type "keyframe completion" needs an assigned <Picture N>',
                              section='summary')
    if context.video_number is not None and 'reference generation' not in declared:
        findings.note('the previs is assigned as a structural video; the prompt declares '
                      + ', '.join(declared))


def _check_retention(context: PromptContext, body: str, declared: set[int],
                     findings: _Findings) -> None:
    subject = {item.subject_number: item for item in context.subjects}
    known_subjects = set(subject) | ({context.environment_subject_number}
                                     if context.environment_subject_number else set())
    for line in body.splitlines():
        if _VOICE.search(line):
            findings.repairable('RETENTION_VOICE_ID',
                                'retention_analysis: must not assign a voice ID',
                                section='retention_analysis')
        match = _RETENTION_LINE.match(line)
        if match is None:
            continue
        number = int(match.group('number'))
        value = match.group('value')
        kind = match.group('kind')
        if kind == '<Subject':
            if value not in VISUAL_RETENTION:
                findings.critical('RETENTION_VALUE',
                                  f'<Subject {number}>: {value!r} is not a visual retention value',
                                  section='retention_analysis')
            if known_subjects and number not in known_subjects:
                findings.critical('REFERENCE_UNKNOWN_SUBJECT',
                                  f'retention_analysis names unassigned <Subject {number}>',
                                  section='retention_analysis')
            if declared and number not in declared:
                findings.critical('RETENTION_UNDECLARED_SUBJECT',
                                  f'retention_analysis names <Subject {number}>, which '
                                  'subject_definitions does not declare',
                                  section='retention_analysis')
        elif kind == '<Video':
            if value not in VISUAL_RETENTION:
                findings.critical('RETENTION_VALUE',
                                  f'<Video {number}>: {value!r} is not a visual retention value',
                                  section='retention_analysis')
            if context.video_number is not None and number != context.video_number:
                findings.critical('REFERENCE_UNKNOWN_VIDEO',
                                  f'retention_analysis names unassigned <Video {number}>',
                                  section='retention_analysis')
        else:
            if value not in AUDIO_RETENTION:
                findings.critical('RETENTION_VALUE',
                                  f'<Audio {number}>: {value!r} is not an audio retention value',
                                  section='retention_analysis')
            assigned = _audio_assignment(context)
            if assigned is None:
                findings.unknown('audio reference retention cannot be verified: the Director '
                                 'packet carries no audio assignment')
            elif number not in assigned:
                findings.critical('REFERENCE_UNKNOWN_AUDIO',
                                  f'retention_analysis names unassigned <Audio {number}>',
                                  section='retention_analysis')
            elif assigned == (1,) and value != 'reference':
                findings.repairable('RETENTION_VALUE',
                                    f'<Audio {number}> is the voice reference and must use '
                                    f'"reference", not {value!r}',
                                    section='retention_analysis')


def _check_references(context: PromptContext, document: _Document, findings: _Findings) -> None:
    subject = {item.subject_number: item for item in context.subjects}
    allowed = set(subject) | ({context.environment_subject_number}
                              if context.environment_subject_number else set())
    for name in HEADINGS:
        if name in ('subject_definitions', 'retention_analysis'):
            continue
        body = _section_text(document, name)
        for number in {int(item) for item in _SUBJECT.findall(body)}:
            if allowed and number not in allowed:
                findings.critical('REFERENCE_UNKNOWN_SUBJECT',
                                  f'{name}: names unassigned <Subject {number}>', section=name)
        for number in {int(item) for item in _PICTURE.findall(body)}:
            if context.pictures and number not in context.pictures:
                findings.critical('REFERENCE_UNKNOWN_PICTURE',
                                  f'{name}: names unassigned <Picture {number}>', section=name)
            if number > 9:
                findings.critical('REFERENCE_PICTURE_LIMIT',
                                  'MiniMax H3 accepts at most nine images; '
                                  f'<Picture {number}> exceeds that limit', section=name)
        for number in {int(item) for item in _VIDEO.findall(body)}:
            if context.video_number is not None and number != context.video_number:
                findings.critical('REFERENCE_UNKNOWN_VIDEO',
                                  f'{name}: <Video {number}> is not the assigned structural '
                                  'video', section=name)
        if _AUDIO.search(body):
            assigned = _audio_assignment(context)
            if assigned is None:
                findings.unknown('audio reference numbers are declared by the prompt but the '
                                 'Director packet carries no audio assignment; they are not '
                                 'confirmed as physically attached')
            else:
                for number in {int(item) for item in _AUDIO.findall(body)}:
                    if number not in assigned:
                        findings.critical('REFERENCE_UNKNOWN_AUDIO',
                                          f'{name}: <Audio {number}> is not the assigned voice '
                                          'reference', section=name)
        if _DIALOGUE.search(body) and name != 'detailed_description':
            findings.critical('SPEECH_TAG_OUTSIDE_DESCRIPTION',
                              f'{name}: a <d> dialogue tag belongs only to the shot description',
                              section=name)
        # Local identity constructs (name/Subject/Picture pairs inside
        # multi-character paragraphs) are resolved by validate_identity_bindings.


def _check_montage(context: PromptContext, body: str, findings: _Findings):
    spans = _shot_spans(body)
    if not context.shots:
        findings.unknown('the packet declares no readable shot boundary; montage labels are '
                         'checked for format only')
    numbers = [number for number, _, _ in spans]
    if not numbers:
        findings.critical('MONTAGE_NO_LABELS',
                          'detailed_description: no [Shot N] label was found',
                          section='detailed_description')
        return spans
    if numbers != list(range(1, len(numbers) + 1)):
        findings.critical('MONTAGE_SEQUENCE',
                          'shot labels must run [Shot 1], [Shot 2], ... without gaps or '
                          f'reordering; found {numbers}', section='detailed_description')
    if context.shots and len(numbers) != len(context.shots):
        findings.critical('MONTAGE_COUNT',
                          f'the Shot Contract has {len(context.shots)} shots but the prompt '
                          f'declares {len(numbers)}', section='detailed_description')
    if context.duration_s is not None:
        for number, start, end in spans:
            text = body[start:end]
            cut = _cut_timecode(text)
            if cut is None:
                continue
            value = cut[0]
            if value > context.duration_s + Decimal('0.001'):
                findings.critical('MONTAGE_TIME',
                                  f'[Shot {number}] timecode {_mmss(value)} is outside '
                                  f'the take duration {format_seconds(context.duration_s)} s',
                                  section='detailed_description', shot=number)
    for number, start, end in spans:
        text = body[start:end]
        canonical = _shot_bounds(context, number)
        cut = _cut_timecode(text)
        if number == 1:
            leading = _leading_timecode(text)
            if leading is not None:
                findings.repairable('MONTAGE_FIRST_TIMECODE',
                                    '[Shot 1] must not carry a timecode or an interval',
                                    section='detailed_description', shot=1)
            continue
        if cut is None:
            findings.critical('MONTAGE_MISSING_TIMECODE',
                              f'[Shot {number}] has no MM:SS.mmm cut time after its label',
                              section='detailed_description', shot=number)
            continue
        value = cut[0]
        if canonical is not None:
            expected = canonical.start_s
            if abs(value - expected) > Decimal('1.000'):
                findings.critical('MONTAGE_TIME',
                                  f'[Shot {number}] states {_mmss(value)} but the Shot '
                                  f'Contract cuts at {_mmss(expected)}',
                                  section='detailed_description', shot=number)
            elif value != expected:
                findings.repairable('MONTAGE_TIMECODE',
                                    f'[Shot {number}] states {_mmss(value)} but the Shot '
                                    f'Contract cuts at {_mmss(expected)}',
                                    section='detailed_description', shot=number)
    return spans


def _dialogue_tags(text: str):
    tags = []
    for match in _DIALOGUE.finditer(text):
        body = match.group('body')
        language = None
        content = body
        found = re.match(r'\s*\[([^\]]*)\]\s*(.*)$', body, re.S)
        if found is not None:
            language = found.group(1)
            content = found.group(2)
        tags.append({'start': match.start(), 'end': match.end(),
                     'language': _language(language), 'text': content.strip()})
    return tags


def _speaker_window(text: str, position: int, floor: int) -> str:
    start = max(floor, _sentence_start(text, position))
    return text[start:position]


def _candidate_events(context: PromptContext, shot: CanonicalShot | None):
    if shot is None:
        return list(context.speech)
    inside = [item for item in context.speech if shot.start_s <= item.start_s < shot.end_s]
    return inside or [item for item in context.speech
                      if item.start_s < shot.end_s and item.end_s > shot.start_s]


def _match_tag(tag, event: CanonicalSpeech) -> bool:
    return (_normalise_dialogue(tag['text']) == _normalise_dialogue(event.text))


def _identify_tags(context, shot, tags, windows, findings, shot_number):
    """Identify every dialogue tag by exact wording, then by exact event order."""
    candidates = _candidate_events(context, shot)
    identified: dict[int, CanonicalSpeech] = {}
    used: set[str] = set()
    for index, tag in enumerate(tags):
        matches = [item for item in candidates if _match_tag(tag, item)]
        if not matches:
            continue
        window = windows[index]
        mentioned = [item for item in matches if _speaker_mentioned(window, item, context)]
        if len(mentioned) == 1:
            # A used event here means the same authored line was written twice.
            identified[index] = mentioned[0]
            used.add(mentioned[0].event_id)
        elif len(matches) == 1:
            identified[index] = matches[0]
            used.add(matches[0].event_id)
        elif len([item for item in matches if item.event_id not in used]) == 1:
            identified[index] = next(item for item in matches if item.event_id not in used)
            used.add(identified[index].event_id)
        else:
            findings.critical('SPEECH_AMBIGUOUS_IDENTIFICATION',
                              'a spoken line matches more than one canonical event and the '
                              'speaker cannot be proved from the sentence',
                              section='detailed_description', shot=shot_number)
    leftovers = [index for index in range(len(tags)) if index not in identified]
    remaining = [item for item in candidates if item.event_id not in used]
    if leftovers and len(leftovers) == len(remaining):
        ordered_tags = sorted(leftovers, key=lambda item: tags[item]['start'])
        ordered_events = sorted(remaining, key=lambda item: (item.start_s, item.event_id))
        for index, event in zip(ordered_tags, ordered_events):
            identified[index] = event
            findings.repairable('SPEECH_RESTORE_TEXT',
                                f'{event.event_id}: the spoken words or language do not match the '
                                'contract and are restored',
                                section='detailed_description', shot=shot_number)
    elif leftovers:
        for index in leftovers:
            findings.critical('SPEECH_UNAUTHORIZED_DIALOGUE',
                              'a <d> line matches no canonical speech event and cannot be '
                              'assigned by exact event order',
                              section='detailed_description', shot=shot_number)
    return identified


_SPEECH_VERB = re.compile(
    r'\b(?:says|speaks|speak|whispers|asks|replies|answers|continues|begins|adds|'
    r'murmurs|mutters|shouts|calls|states|announces|explains)\b', re.I)


def _attributed_speaker(window: str, context: PromptContext):
    """The mention that owns the speech verb closest to the dialogue tag.

    The addressee is usually introduced after the verb, so the last mention
    before the verb is the speaker phrase, not the listener.
    """
    mentions = [item for item in _mentions(window, context) if item[2] in ('subject', 'name')]
    if not mentions:
        return None
    verb = _SPEECH_VERB.search(window)
    if verb is None:
        return None
    before = [item for item in mentions if item[1] <= verb.start()]
    return before[-1] if before else None


def _speaker_mentioned(window: str, event: CanonicalSpeech, context: PromptContext) -> bool:
    attributed = _attributed_speaker(window, context)
    if attributed is None:
        return False
    if attributed[2] == 'subject':
        return attributed[3] == event.subject_number
    return attributed[3] == event.actor_label


def _check_deterministic_speech(context: PromptContext, body: str, findings: _Findings):
    """Compare the document with the protected plan; no speaker heuristics run."""
    from .speech_assembly import build_speech_plan, verify_compiled_speech
    try:
        plan = build_speech_plan(context)
        report = verify_compiled_speech(body, context, plan, is_body=True)
    except Exception as exc:                      # a protected event is not writable
        findings.critical('SPEECH_ASSEMBLY', str(exc), section='detailed_description')
        return
    for failure in report['failures']:
        findings.critical('SPEECH_ASSEMBLY', failure, section='detailed_description')
    if report['dialogue_integrity'] != PASS:
        findings.critical('SPEECH_DIALOGUE_INTEGRITY',
                          'the compiled dialogue does not equal the protected speech events',
                          section='detailed_description')
    if report['speaker_binding'] != PASS:
        findings.critical('SPEECH_SPEAKER_BINDING',
                          'a protected speaker block is missing from its assigned shot',
                          section='detailed_description')
    if report['timing_integrity'] != PASS:
        findings.critical('SPEECH_TIMING_INTEGRITY',
                          'a protected speech interval is not written exactly',
                          section='detailed_description')
    if report['voice_integrity'] != PASS:
        findings.critical('SPEECH_VOICE_INTEGRITY',
                          'a protected voice identifier is not written exactly',
                          section='detailed_description')
    if report['continuity_integrity'] != PASS:
        findings.critical('SPEECH_CONTINUITY_INTEGRITY',
                          'a line that crosses a cut lacks its continuity declaration',
                          section='detailed_description')
    if not context.speech:
        findings.note('the protected speech contract declares silence; no <d> line is allowed')


def _check_speech(context: PromptContext, body: str, spans, findings: _Findings):
    opens = body.count('<d>')
    closes = body.count('</d>')
    if opens != closes or len(_DIALOGUE.findall(body)) != opens:
        findings.critical('SPEECH_UNCLOSED',
                          'the <d> dialogue tags are not opened and closed as a pair',
                          section='detailed_description')
    if context.deterministic_speech:
        _check_deterministic_speech(context, body, findings)
        return
    if not context.speech:
        if _DIALOGUE.search(body):
            for tag in _dialogue_tags(body):
                findings.critical('SPEECH_UNAUTHORIZED_DIALOGUE',
                                  'the prompt contains a spoken line but the packet declares '
                                  'no speech event', section='detailed_description')
        return
    seen: dict[str, int] = {}
    voices = context.voice_numbers()
    for number, start, end in spans:
        shot = _shot_bounds(context, number)
        text = body[start:end]
        tags = _dialogue_tags(text)
        windows = [_speaker_window(text, tag['start'],
                                   tags[index - 1]['end'] if index else 0)
                   for index, tag in enumerate(tags)]
        identified = _identify_tags(context, shot, tags, windows, findings, number)
        for index, tag in enumerate(tags):
            event = identified.get(index)
            if event is None:
                continue
            seen[event.event_id] = seen.get(event.event_id, 0) + 1
            if seen[event.event_id] > 1:
                findings.critical('SPEECH_DUPLICATE_LINE',
                                  f'{event.event_id}: the authored line is spoken more than once',
                                  section='detailed_description', shot=number)
                continue
            if _language(tag['language']).casefold() != _language(event.language).casefold():
                findings.repairable('SPEECH_LANGUAGE',
                                    f'{event.event_id}: the language marker is restored to '
                                    f'[{event.language}]',
                                    section='detailed_description', shot=number)
            if _normalise_dialogue(tag['text']) != _normalise_dialogue(event.text):
                findings.repairable('SPEECH_RESTORE_TEXT',
                                    f"{event.event_id}: the spoken words are restored from the "
                                    "contract",
                                    section='detailed_description', shot=number)
            _check_speaker_binding(context, number, windows[index], event, voices, findings)
    for event in context.speech:
        if seen.get(event.event_id):
            continue
        shot = context.shot_for_time(event.start_s)
        if shot is not None and shot.number in [item[0] for item in spans]:
            findings.critical('SPEECH_MISSING_LINE',
                              f'{event.event_id}: the authored line does not appear in '
                              f'[Shot {shot.number}]', section='detailed_description',
                              shot=shot.number)
        else:
            findings.unknown(f'{event.event_id}: the starting shot is not present in the '
                             'prompt montage')


def _check_speaker_binding(context, shot_number, window, event, voices, findings):
    mentions = [item for item in _mentions(window, context) if item[2] in ('subject', 'name')]
    voice_tags = [match for match in _VOICE.finditer(window)
                  if match.end() <= len(window)]
    speaker_number = event.subject_number
    speaker_voice = voices.get(event.actor_id)
    if speaker_number is None:
        findings.unknown(f'{event.event_id}: the speaker has no Subject binding; the speaker '
                         'clause cannot be checked')
        return
    if not any((item[2] == 'subject' and item[3] == speaker_number) or
               (item[2] == 'name' and item[3] == event.actor_label) for item in mentions):
        for match in _VOICE.finditer(window):
            owner = _owner(mentions, match.start())
            if owner is not None and owner[2] in ('subject', 'name'):
                findings.critical('SPEECH_VOICE_ON_LISTENER',
                                  f'{event.event_id}: a voice ID is attached to {owner[4]!r} '
                                  f'while the canonical speaker {event.actor_label!r} is not '
                                  'named in the sentence',
                                  section='detailed_description', shot=shot_number)
                return
        findings.unknown(f'{event.event_id}: the speaker is not named in the same sentence; the '
                         'programmatic binding stops at an unresolved anaphor')
        return
    if speaker_voice is None:
        findings.unknown(f'{event.event_id}: the packet assigns no voice number')
        return
    verb = _SPEECH_VERB.search(window)
    speaker_phrase = window[:verb.start()] if verb is not None else window
    attached = [int(item) for item in _PICTURE.findall(speaker_phrase)]
    if attached and event.picture_number is not None and \
            any(item != event.picture_number for item in attached):
        findings.critical('IDENTITY_PICTURE_MISMATCH',
                          f'{event.event_id}: the speaker {event.actor_label!r} carries '
                          f'<Picture {attached[-1]}>, not the resolved '
                          f'<Picture {event.picture_number}>',
                          section='detailed_description', shot=shot_number)
    kept = None
    for match in voice_tags:
        numbers = _voice_numbers(match.group(0))
        owner = _owner(mentions, match.start())
        if len(numbers) != 1:
            findings.unknown(f'{event.event_id}: a multi-speaker voice tag cannot be checked')
            continue
        if owner is None:
            findings.unknown(f'{event.event_id}: a voice tag has no provable owner')
            continue
        owned_by_speaker = ((owner[2] == 'subject' and owner[3] == speaker_number) or
                            (owner[2] == 'name' and owner[3] == event.actor_label))
        if not owned_by_speaker:
            findings.repairable('SPEECH_VOICE_ON_LISTENER',
                                f'{event.event_id}: the voice ID (S{numbers[0]}) is attached to '
                                f'{owner[4]!r}, not to the speaker {event.actor_label!r}',
                                section='detailed_description', shot=shot_number)
            continue
        if numbers[0] != speaker_voice:
            findings.repairable('SPEECH_VOICE_NUMBER',
                                f'{event.event_id}: (S{numbers[0]}) is not the canonical voice '
                                f'(S{speaker_voice}) of {event.actor_label!r}',
                                section='detailed_description', shot=shot_number)
        if kept is not None:
            findings.repairable('SPEECH_DUPLICATE_VOICE_ID',
                                f'{event.event_id}: more than one voice ID is attached to the '
                                'speaker', section='detailed_description', shot=shot_number)
        kept = match
    if kept is None and not any(item[2] == 'name' or item[2] == 'subject'
                                for item in mentions):
        return
    if kept is None:
        findings.repairable('SPEECH_MISSING_VOICE_ID',
                            f'{event.event_id}: the speaker {event.actor_label!r} carries no '
                            f'voice ID; (S{speaker_voice}) is restored',
                            section='detailed_description', shot=shot_number)
    if event.addressee_number is not None:
        address = re.search(r'\bto\s+(?:<Subject\s+(\d+)>|([A-Z][\w-]*))', window)
        if address is not None:
            target = int(address.group(1)) if address.group(1) else address.group(2)
            if isinstance(target, int) and target != event.addressee_number:
                findings.critical('SPEECH_ADDRESSEE_MISMATCH',
                                  f'{event.event_id}: the addressee <Subject {target}> is not '
                                  f'the resolved addressee '
                                  f'<Subject {event.addressee_number}>',
                                  section='detailed_description', shot=shot_number)
            elif isinstance(target, str) and event.addressee_label and \
                    target != event.addressee_label:
                findings.critical('SPEECH_ADDRESSEE_MISMATCH',
                                  f'{event.event_id}: the addressee {target!r} is not the '
                                  f'resolved addressee {event.addressee_label!r}',
                                  section='detailed_description', shot=shot_number)
    elif event.addressee_ids:
        address = re.search(r'\bto\s+(?:<Subject\s+(\d+)>|([A-Z][\w-]*))', window)
        if address is not None:
            targets = [context.subject_for_entity(item) for item in event.addressee_ids]
            targets = [item for item in targets if item is not None]
            target = int(address.group(1)) if address.group(1) else address.group(2)
            allowed = {item.subject_number for item in targets} if isinstance(target, int) else {item.label for item in targets}
            if target not in allowed:
                findings.critical('SPEECH_ADDRESSEE_MISMATCH',
                                  f'{event.event_id}: addressee {target!r} is not in the resolved group {event.addressee_ids!r}',
                                  section='detailed_description', shot=shot_number)
    start_time, start_ambiguous, end_time, end_ambiguous = _speech_time_markers(window)
    if start_ambiguous or end_ambiguous:
        findings.unknown(f'{event.event_id}: the sentence states more than one start or end '
                         'time; the speech interval is not compared')
        return
    if start_time is None and end_time is None:
        findings.unknown(f'{event.event_id}: no start time is stated before the line')
        return
    if start_time is not None:
        value = start_time[0]
        if value != event.start_s:
            if abs(value - event.start_s) <= Decimal('1.000'):
                findings.repairable('SPEECH_START_TIME',
                                    f'{event.event_id}: the stated start {_mmss(value)} is '
                                    f'restored to the contracted {_mmss(event.start_s)}',
                                    section='detailed_description', shot=shot_number)
            else:
                findings.critical('SPEECH_START_TIME',
                                  f'{event.event_id}: the stated start {_mmss(value)} is not the '
                                  f'contracted {_mmss(event.start_s)}',
                                  section='detailed_description', shot=shot_number)
    if end_time is not None:
        value = end_time[0]
        if value != event.end_s:
            if abs(value - event.end_s) <= Decimal('1.000'):
                findings.repairable('SPEECH_END_TIME',
                                    f'{event.event_id}: the stated end {_mmss(value)} is '
                                    f'restored to the contracted {_mmss(event.end_s)}',
                                    section='detailed_description', shot=shot_number)
            else:
                findings.critical('SPEECH_END_TIME',
                                  f'{event.event_id}: the stated end {_mmss(value)} is not the '
                                  f'contracted {_mmss(event.end_s)}',
                                  section='detailed_description', shot=shot_number)


def _check_voice_stability(context: PromptContext, body: str, findings: _Findings) -> None:
    voices = context.voice_numbers()
    subject = {item.subject_number: item for item in context.subjects}
    owners: dict[int, set[int]] = {}
    unresolved = False
    for match in _VOICE.finditer(body):
        numbers = _voice_numbers(match.group(0))
        if len(numbers) != 1:
            unresolved = True
            continue
        window = _speaker_window(body, match.start(), 0)
        mentions = [item for item in _mentions(window, context) if item[2] in ('subject', 'name')]
        owner = _owner(mentions, len(window))
        if owner is None:
            unresolved = True
            continue
        if owner[2] == 'subject':
            owners.setdefault(owner[3], set()).add(numbers[0])
        else:
            found = next((item for item in context.subjects if item.label == owner[3]), None)
            if found is None:
                unresolved = True
                continue
            owners.setdefault(found.subject_number, set()).add(numbers[0])
    for number, found in sorted(owners.items()):
        if len(found) > 1:
            findings.repairable('SPEECH_VOICE_INSTABILITY',
                                f'<Subject {number}> is given more than one voice ID '
                                f'({", ".join("S" + str(item) for item in sorted(found))})',
                                section='detailed_description')
            continue
        canonical = voices.get(subject[number].entity_id) if number in subject else None
        if canonical is not None and found != {canonical}:
            findings.repairable('SPEECH_VOICE_NUMBER',
                                f'<Subject {number}> uses (S{next(iter(found))}) instead of the '
                                f'canonical (S{canonical})', section='detailed_description')
    used: dict[int, int] = {}
    for number, found in owners.items():
        if len(found) != 1:
            continue
        value = next(iter(found))
        if value in used and used[value] != number:
            findings.repairable('SPEECH_VOICE_SHARED',
                                f'(S{value}) is attached to two different Subjects '
                                f'(<Subject {used[value]}> and <Subject {number}>)',
                                section='detailed_description')
        used.setdefault(value, number)
    if unresolved:
        findings.unknown('some voice IDs are not attached to a named or Subject-bound speaker; '
                         'their numbering is checked only where the owner is provable')


def _check_scenetrans(context: PromptContext, body: str, spans, findings: _Findings) -> None:
    markers = re.findall(r'<scenetrans>', body)
    if len(markers) % 2:
        findings.critical('SPEECH_SCENETRANS',
                          '<scenetrans> must be written as a pair', section='detailed_description')
    crossing = [event for event in context.speech
                if any(shot.start_s < event.start_s < shot.end_s < event.end_s
                       for shot in context.shots)]
    if crossing and not markers:
        findings.critical('SPEECH_SCENETRANS_MISSING',
                          'a spoken line continues across a cut but no <scenetrans> pair is '
                          'present', section='detailed_description')
    if markers and not crossing:
        findings.note('<scenetrans> is present although no authored line spans a cut in the '
                      'contract')
    if '<cutoff>' in body:
        last = max(context.speech, key=lambda item: item.end_s) if context.speech else None
        if last is None or (context.duration_s is not None and
                            last.end_s < context.duration_s - Decimal('0.001')):
            findings.repairable('SPEECH_CUTOFF_UNPROVEN',
                                '<cutoff> is present but no authored line is cut off by the end '
                                'of the take', section='detailed_description')
    elif context.speech and context.duration_s is not None:
        last = max(context.speech, key=lambda item: item.end_s)
        if abs(last.end_s - context.duration_s) <= Decimal('0.001'):
            findings.unknown('the last line ends exactly at the end of the take; whether it is '
                             'cut off is not stated by the contract')


def _check_soundscape(context: PromptContext, body: str, findings: _Findings) -> None:
    if _DIALOGUE.search(body):
        findings.critical('SPEECH_DUPLICATED_IN_SOUNDSCAPE',
                          'overall_soundscape must not contain a <d> dialogue tag',
                          section='overall_soundscape')
    for event in context.speech:
        words = _normalise_space(event.text).casefold()
        if len(words.split()) >= 3 and words in _normalise_space(body).casefold():
            findings.critical('SPEECH_DUPLICATED_IN_SOUNDSCAPE',
                              f'{event.event_id}: the spoken words are repeated in '
                              'overall_soundscape', section='overall_soundscape')


def _check_silence(context: PromptContext, body: str, findings: _Findings) -> None:
    if not context.speech or context.duration_s is None:
        return
    last = max(context.speech, key=lambda item: (item.end_s, item.start_s))
    if last.end_s >= context.duration_s - Decimal('0.001'):
        return
    if _SPEECH_END_STATEMENT.search(body):
        return
    findings.repairable('SPEECH_END_UNSTATED',
                        f'{last.event_id}: the last line ends at {_mmss(last.end_s)} and no '
                        'explicit end of speech is stated', section='detailed_description')


def _check_all(prompt: str, context: PromptContext, findings: _Findings) -> dict:
    checks = {}
    _check_wrapper(prompt, findings)
    document = _document(prompt)
    _check_structure(document, findings)
    declared = _check_subject_definitions(
        context, _section_text(document, 'subject_definitions'), findings)
    _check_task_type(context, _section_text(document, 'summary'), findings)
    _check_retention(context, _section_text(document, 'retention_analysis'), declared, findings)
    _check_references(context, document, findings)
    for item in validate_identity_bindings(prompt, context):
        findings.items.append(Finding(item.code, item.severity, item.detail,
                                      item.section, item.shot))
    detailed = _section_text(document, 'detailed_description')
    spans = _check_montage(context, detailed, findings)
    _check_speech(context, detailed, spans, findings)
    if not context.deterministic_speech:
        _check_voice_stability(context, detailed, findings)
    _check_scenetrans(context, detailed, spans, findings)
    _check_soundscape(context, _section_text(document, 'overall_soundscape'), findings)
    _check_silence(context, detailed, findings)
    from .delivery_guard import check_delivery
    check_delivery(prompt, context, findings)

    def status(prefixes):
        if any(item.critical and item.code.startswith(prefixes) for item in findings.items):
            return FAIL
        if any(item.severity == 'repair' and item.code.startswith(prefixes)
               for item in findings.items):
            return UNVERIFIED
        return PASS

    checks['structure'] = status(('STRUCTURE',))
    checks['document'] = status(('DOCUMENT_',))
    checks['task_type'] = status(('TASK_TYPE',))
    checks['retention'] = status(('RETENTION',))
    checks['references'] = status(('REFERENCE_', 'IDENTITY_'))
    checks['montage'] = status(('MONTAGE_',))
    checks['speech'] = status(('SPEECH_',))
    checks['identity'] = status(('IDENTITY_',))
    if context.delivery_spec_json:
        checks['cast_lock'] = status(('CAST_',))
        if checks['cast_lock'] != FAIL and any(x.startswith(('CAST_UNVERIFIED','CAST_TIMELINE_UNVERIFIED')) for x in findings.unverified):
            checks['cast_lock'] = UNVERIFIED
        checks['staging_lock'] = status(('STAGING_',))
        checks['speech_gap'] = status(('SPEECH_GAP_',))
        checks['spatial_semantics'] = UNVERIFIED
        checks['actual_media_routing'] = UNVERIFIED
        checks['generated_video'] = UNVERIFIED
    if not context.complete:
        for item in context.missing:
            findings.unknown(item)
    return checks


def _status(findings: _Findings) -> str:
    if any(item.critical for item in findings.items):
        return FAIL
    if findings.unverified or any(item.severity == 'repair' for item in findings.items):
        return UNVERIFIED
    return PASS


def _status_after_repair(findings: _Findings, repairs) -> str:
    if any(item.critical for item in findings.items):
        return FAIL
    if any(item.severity == 'repair' for item in findings.items):
        return UNVERIFIED
    if findings.unverified:
        return UNVERIFIED
    if repairs:
        return REPAIRED
    return PASS


# --- public API ---------------------------------------------------------------------------------------------------


def _identity_unresolved_findings(identity_report):
    result = []
    for item in (identity_report or {}).get('unresolved', ()) or ():
        code = item.get('code') or 'IDENTITY_AMBIGUOUS_BINDING'
        result.append(Finding(code, 'critical', item.get('detail', 'unresolved identity'),
                              item.get('section'), item.get('shot')))
    return result


def _identity_repair_findings(identity_report):
    result = []
    for item in (identity_report or {}).get('repairs', ()) or ():
        field = item.get('field')
        if field == 'picture_number':
            code = 'IDENTITY_PICTURE_MISMATCH'
        elif field == 'proxy_color':
            code = 'IDENTITY_PROXY_MISMATCH'
        else:
            code = 'IDENTITY_SUBJECT_MISMATCH'
        detail = (f"{item.get('label') or item.get('entity_id')}: {field} "
                  f"{item.get('old')} -> {item.get('new')}; "
                  f"source={item.get('source', 'canonical identity registry')}")
        result.append(Finding(code, 'repair', detail,
                              item.get('section'), item.get('shot')))
    return result


def validate_final_prompt(prompt: str, packet) -> FinalPromptReport:
    """Check a finished six-field H3 prompt without changing it."""
    context = prompt_context(packet)
    text = prompt if isinstance(prompt, str) else ''
    findings = _Findings()
    checks = _check_all(text, context, findings)
    identity_unresolved = [
        {'code': item.code, 'detail': item.detail,
         'section': item.section, 'shot': item.shot}
        for item in findings.items
        if item.code in ('IDENTITY_AMBIGUOUS_BINDING', 'SPEECH_SPEAKER_BINDING',
                         'SPEECH_ADDRESSEE_BINDING')
    ]
    identity_report = {
        'schema': IDENTITY_NORMALIZATION_SCHEMA,
        'status': 'UNRESOLVED' if identity_unresolved else 'PASS',
        'repairs': [],
        'unresolved': identity_unresolved,
    }
    return FinalPromptReport(
        status=_status(findings), findings=tuple(findings.items), repairs=(),
        checks=tuple(sorted(checks.items())), notes=tuple(findings.notes),
        unverified=tuple(findings.unverified),
        context_source=context.source, context_complete=context.complete,
        words=len(text.split()), identity_normalization=identity_report)


def diagnose_speech(prompt: str, packet) -> str:
    """Text report of the exact speech parsing the gate performed.

    This is diagnostics only: it never changes the prompt and never decides a
    status.  It shows the canonical event, the source window, every timecode
    with its role (start / end / neutral) and the selected markers.
    """
    context = prompt_context(packet)
    text = prompt if isinstance(prompt, str) else ''
    document = _document(text)
    detailed = _section_text(document, 'detailed_description')
    lines = [
        '[FINAL GATE SPEECH DIAGNOSTICS]',
        f'context_source: {context.source}',
        f'context_complete: {context.complete}',
        f'speech_events: {len(context.speech)}',
        f'prompt_characters: {len(text)}',
    ]
    if context.missing:
        lines.append('context_missing: ' + ' | '.join(context.missing))
    lines.append('[CANONICAL SPEECH EVENTS]')
    for event in context.speech:
        lines.append(
            f'{event.event_id} | actor={event.actor_id}/{event.actor_label} | '
            f'subject={event.subject_number} | picture={event.picture_number} | '
            f'language={event.language} | start={format_seconds(event.start_s)} | '
            f'end={format_seconds(event.end_s)} | '
            f'addressee={event.addressee_id}/{event.addressee_label}/'
            f'{event.addressee_number}')
        lines.append(f'  words: {event.text}')
    lines.append('[SHOT TAG PARSING]')
    spans = _shot_spans(detailed)
    if not spans:
        lines.append('no [Shot N] label found in detailed_description')
    for number, start, end in spans:
        shot = _shot_bounds(context, number)
        segment = detailed[start:end]
        tags = _dialogue_tags(segment)
        windows = [_speaker_window(segment, tag['start'],
                                   tags[index - 1]['end'] if index else 0)
                   for index, tag in enumerate(tags)]
        identified = _identify_tags(context, shot, tags, windows, _Findings(), number)
        for index, tag in enumerate(tags):
            event = identified.get(index)
            window = windows[index]
            markers = _speech_time_markers(window)
            times = [(match.group(0), _time_role(window, match))
                     for match in _TIME.finditer(window)]
            lines.append(f'[Shot {number}] tag {index + 1}: '
                         f'language={tag["language"]!r} text={tag["text"]!r}')
            lines.append(f'  source_window: {window.strip()!r}')
            lines.append(f'  identified: {event.event_id if event else "UNRESOLVED"}')
            if event is not None:
                lines.append(f'  canonical: start={format_seconds(event.start_s)} '
                             f'end={format_seconds(event.end_s)}')
            lines.append(f'  times: {times}')
            lines.append(f'  parsed_start: {markers[0]} ambiguous={markers[1]}; '
                         f'parsed_end: {markers[2]} ambiguous={markers[3]}')
    lines.append('[VALIDATION]')
    report = validate_final_prompt(text, context)
    lines.append(f'status: {report.status}')
    for item in report.findings:
        lines.append(f'{item.code} | {item.severity} | {item.detail}')
    return '\n'.join(lines)


# --- mechanical repair --------------------------------------------------------------------------------------------


def _strip_wrapper(text: str) -> tuple[str, list[Finding]]:
    repairs = []
    value = text
    if value.startswith('\ufeff'):
        value = value[1:]
        repairs.append(Finding('DOCUMENT_BOM', 'repair', 'removed the leading byte-order mark'))
    lines = value.splitlines()
    kept = [line for line in lines if not _FENCE_LINE.match(line)]
    if len(kept) != len(lines):
        value = '\n'.join(kept)
        repairs.append(Finding('DOCUMENT_FENCE', 'repair', 'removed the Markdown code fence'))
    return value, repairs


def _rewrite_lines(document: _Document) -> tuple[list[str], list[Finding]]:
    repairs = []
    lines = list(document.lines)
    for index, name in document.aliases:
        lines[index] = name + ':'
        repairs.append(Finding('STRUCTURE_HEADING_ALIAS', 'repair',
                               f'rewrote the field heading as {name}:'))
    return lines, repairs


def _clean_markdown(lines):
    repairs = []
    cleaned = []
    for line in lines:
        value = line
        if _MARKDOWN_RULE.match(value):
            repairs.append(Finding('DOCUMENT_MARKDOWN', 'repair',
                                   'removed a Markdown horizontal rule'))
            continue
        if _MARKDOWN_HEADING.match(value):
            value = _MARKDOWN_HEADING.sub('', value)
            repairs.append(Finding('DOCUMENT_MARKDOWN', 'repair',
                                   'removed a Markdown heading marker'))
        if _BOLD.search(value):
            value = _BOLD.sub('', value)
            repairs.append(Finding('DOCUMENT_MARKDOWN', 'repair',
                                   'removed bold Markdown markers'))
        cleaned.append(value)
    return cleaned, repairs


def _apply_edits(text: str, edits) -> str:
    for start, end, replacement in sorted(edits, key=lambda item: (item[0], item[1]),
                                          reverse=True):
        text = text[:start] + replacement + text[end:]
    return text


def _swap_body(lines, span, text, separator):
    """Replace a section body while keeping its surrounding blank lines."""
    start, end = span
    original = lines[start:end]
    lead = 0
    while lead < len(original) and not original[lead].strip():
        lead += 1
    tail = 0
    while tail < len(original) - lead and not original[-1 - tail].strip():
        tail += 1
    lines[start:end] = [''] * lead + text.split(separator) + [''] * tail


def _repair_voice_binding(segment, tag, window, event, context):
    """Return local edits that move the voice ID onto the canonical speaker."""
    voices = context.voice_numbers()
    speaker_number = event.subject_number
    voice = voices.get(event.actor_id)
    if speaker_number is None or voice is None:
        return [], []
    window_start = tag['start'] - len(window)
    mentions = [item for item in _mentions(window, context) if item[2] in ('subject', 'name')]
    speaker_mentions = [item for item in mentions
                        if (item[2] == 'subject' and item[3] == speaker_number) or
                        (item[2] == 'name' and item[3] == event.actor_label)]
    if not speaker_mentions:
        return [], []
    voice_matches = list(_VOICE.finditer(window))
    keeps = []
    edits = []
    repairs = []
    for match in voice_matches:
        owner = _owner(mentions, match.start())
        numbers = _voice_numbers(match.group(0))
        owned = owner is not None and (
            (owner[2] == 'subject' and owner[3] == speaker_number) or
            (owner[2] == 'name' and owner[3] == event.actor_label))
        if owned and numbers == [voice] and not keeps:
            keeps.append(match)
            continue
        remove_start = window_start + match.start()
        if match.start() > 0 and window[match.start() - 1] == ' ':
            remove_start -= 1
        edits.append((remove_start, window_start + match.end(), ''))
        repairs.append(Finding('SPEECH_VOICE_ATTACHMENT', 'repair',
                               f'{event.event_id}: removed a voice ID attached to '
                               f'{(owner[4] if owner else "an unproved owner")!r}',
                               'detailed_description'))
    if not keeps:
        anchor = speaker_mentions[-1]
        if anchor[2] == 'subject':
            position = window_start + anchor[1]
            edits.append((position, position, f' (S{voice})'))
        else:
            position = window_start + anchor[0]
            if any(item[2] == 'subject' and item[3] == speaker_number
                   for item in speaker_mentions):
                edits.append((position, position, f'(S{voice}) '))
            else:
                edits.append((position, position, f'<Subject {speaker_number}> (S{voice}) '))
        repairs.append(Finding('SPEECH_MISSING_VOICE_ID', 'repair',
                               f'{event.event_id}: attached (S{voice}) to '
                               f'{event.actor_label!r}', 'detailed_description'))
    return edits, repairs


def _repair_shots(context, body, *, exact=False):
    spans = _shot_spans(body)
    edits = []
    repairs = []
    for number, start, end in spans:
        text = body[start:end]
        canonical = _shot_bounds(context, number)
        if number == 1:
            leading = _leading_timecode(text)
            if leading is None:
                continue
            value, time_start, time_end = leading
            remove_start = time_start
            before = text[:time_start]
            match = re.search(r'\bAt\s*$', before)
            if match is not None:
                remove_start = match.start()
            remove_end = time_end
            if text[remove_end:remove_end + 1] == ',':
                remove_end += 1
            if text[remove_end:remove_end + 1] == ' ':
                remove_end += 1
            edits.append((start + remove_start, start + remove_end, ''))
            repairs.append(Finding('MONTAGE_FIRST_TIMECODE', 'repair',
                                   '[Shot 1]: removed the leading timecode',
                                   'detailed_description', 1))
            continue
        cut = _cut_timecode(text)
        if canonical is None:
            continue
        if cut is None:
            if exact and len([s for s in context.shots if s.number == number]) == 1:
                label = _SHOT.match(text)
                if label:
                    edits.append((start + label.end(), start + label.end(),
                                  f' At {_mmss(canonical.start_s)},'))
                    repairs.append(Finding('MONTAGE_MISSING_TIMECODE', 'repair',
                                           f'[Shot {number}]: restored cut time',
                                           'detailed_description', number))
            continue
        value, time_start, time_end = cut
        if value != canonical.start_s and (exact or abs(value - canonical.start_s) <= Decimal('1.000')):
            edits.append((start + time_start, start + time_end, _mmss(canonical.start_s)))
            repairs.append(Finding('MONTAGE_TIMECODE', 'repair',
                                   f'[Shot {number}]: cut time restored to '
                                   f'{_mmss(canonical.start_s)}', 'detailed_description',
                                   number))
    return edits, repairs


def _repair_silence(context, body):
    if not context.speech or context.duration_s is None:
        return [], []
    last = max(context.speech, key=lambda item: (item.end_s, item.start_s))
    if last.end_s >= context.duration_s - Decimal('0.001'):
        return [], []
    if _SPEECH_END_STATEMENT.search(body):
        return [], []
    needle = f'<d>[{last.language}] {last.text}</d>'
    position = body.find(needle)
    if position < 0:
        return [], []
    insertion = (f' The line ends at {_mmss(last.end_s)}; no further speech follows.')
    return [(position + len(needle), position + len(needle), insertion)], [
        Finding('SPEECH_END_UNSTATED', 'repair',
                f'{last.event_id}: stated the end of the last line at {_mmss(last.end_s)}',
                'detailed_description')]


def _repair_voice_numbers(context, body):
    voices = context.voice_numbers()
    subject = {item.subject_number: item for item in context.subjects}
    edits = []
    repairs = []
    for match in _VOICE.finditer(body):
        numbers = _voice_numbers(match.group(0))
        if len(numbers) != 1:
            continue
        window = _speaker_window(body, match.start(), 0)
        mentions = [item for item in _mentions(window, context) if item[2] in ('subject', 'name')]
        owner = _owner(mentions, len(window))
        if owner is None:
            continue
        number = owner[3] if owner[2] == 'subject' else next(
            (item.subject_number for item in context.subjects if item.label == owner[3]), None)
        if number is None or number not in subject:
            continue
        expected = voices.get(subject[number].entity_id)
        if expected is not None and numbers != [expected]:
            edits.append((match.start(), match.end(), f'(S{expected})'))
            repairs.append(Finding('SPEECH_VOICE_NUMBER', 'repair',
                                   f'<Subject {number}>: (S{numbers[0]}) restored to (S{expected})',
                                   'detailed_description'))
    return edits, repairs


def _repair_speech_time(tag, window, event, shot_number):
    start_time, start_ambiguous, end_time, end_ambiguous = _speech_time_markers(window)
    if start_ambiguous or end_ambiguous:
        return [], []
    window_start = tag['start'] - len(window)
    edits = []
    repairs = []
    if start_time is not None:
        value, begin, finish = start_time
        if value != event.start_s and abs(value - event.start_s) <= Decimal('1.000'):
            edits.append((window_start + begin, window_start + finish,
                          _mmss(event.start_s)))
            repairs.append(Finding('SPEECH_START_TIME', 'repair',
                                   f'{event.event_id}: start time restored to '
                                   f'{_mmss(event.start_s)}', 'detailed_description',
                                   shot_number))
    if end_time is not None:
        value, begin, finish = end_time
        if value != event.end_s and abs(value - event.end_s) <= Decimal('1.000'):
            edits.append((window_start + begin, window_start + finish,
                          _mmss(event.end_s)))
            repairs.append(Finding('SPEECH_END_TIME', 'repair',
                                   f'{event.event_id}: end time restored to '
                                   f'{_mmss(event.end_s)}', 'detailed_description',
                                   shot_number))
    return edits, repairs


def _repair_retention(body):
    edits = []
    repairs = []
    for match in _VOICE.finditer(body):
        start = match.start()
        if start > 0 and body[start - 1] == ' ':
            start -= 1
        edits.append((start, match.end(), ''))
        repairs.append(Finding('RETENTION_VOICE_ID', 'repair',
                               'removed a voice ID from retention_analysis',
                               'retention_analysis'))
    return edits, repairs


def _repair_task_type(context, summary):
    assigned = _audio_assignment(context)
    task = '[reference generation' + (' + audio reference' if assigned else '') + '] '
    if re.match(r'^\s*\[[^\]]*\]', summary or ''):
        return summary, []
    if not context.pictures and context.video_number is None and not assigned:
        return summary, []
    repaired = task + (summary or '').lstrip()
    return repaired, [Finding('TASK_TYPE_MISSING', 'repair',
                              'summary: restored the assigned reference-generation task type',
                              'summary')]


def _repair_subject_definition_layout(
        context: PromptContext, body: str, separator: str) -> tuple[str, tuple[Finding, ...]]:
    """Place only canonical inline character definitions at the start of a line."""
    edits = []
    for subject in context.subjects:
        if subject.picture_number is None or not subject.label:
            continue
        token = re.escape(f'<Subject {subject.subject_number}>')
        name = re.escape(subject.label)
        picture = re.escape(f'<Picture {subject.picture_number}>')
        definition = (rf'{token}[ \t]+(?:{name}[ \t]*,[ \t]*{picture}'
                      rf'|is[ \t]+{name}[ \t]+from[ \t]+{picture})[ \t]*:')
        for match in re.finditer(rf'(?<=[^\s])[ \t]+(?={definition})', body):
            edits.append((match.start(), match.end(), separator))
    if not edits:
        return body, ()
    return _apply_edits(body, edits), (
        Finding('REFERENCE_DEFINITION_LAYOUT', 'repair',
                'Normalized inline subject declaration', section='subject_definitions'),)


def repair_final_prompt(prompt: str, packet, findings=(), *, correction_mode=False) -> tuple[str, tuple[Finding, ...]]:
    """Apply only the repairs that follow unambiguously from the packet.

    The function re-derives its work from the packet instead of trusting the
    reported findings, so calling it twice is safe.  If the structure is not
    provable, nothing is changed and the critical validation findings stand.
    """
    context = prompt_context(packet)
    text = prompt if isinstance(prompt, str) else ''
    if not text.strip():
        return text, ()
    text, repairs = _strip_wrapper(text)
    document = _document(text)
    names = [name for _, name in document.headings]
    if document.aliases and len(set(names)) == len(names):
        lines, alias_repairs = _rewrite_lines(document)
        text = document.separator.join(lines)
        repairs.extend(alias_repairs)
        document = _document(text)
        names = [name for _, name in document.headings]
    if not names or len(names) != len(set(names)) or names != list(HEADINGS):
        return text, tuple(repairs)

    lines = list(document.lines)
    if document.preamble:
        removed = lines[:document.preamble]
        if any(line.strip() for line in removed):
            lines = lines[document.preamble:]
            repairs.append(Finding('DOCUMENT_PREAMBLE', 'repair',
                                   'removed text before the first H3 field'))
            text = document.separator.join(lines)
            document = _document(text)
            lines = list(document.lines)

    lines, markdown_repairs = _clean_markdown(lines)
    if markdown_repairs:
        repairs.extend(markdown_repairs)
        text = document.separator.join(lines)
        document = _document(text)
        lines = list(document.lines)
        names = [name for _, name in document.headings]
        if names != list(HEADINGS):
            return text, tuple(_dedupe_findings(repairs))
    sections = _sections(document)
    definitions = _section_text(document, 'subject_definitions')
    definitions, layout_repairs = _repair_subject_definition_layout(
        context, definitions, document.separator)
    if layout_repairs:
        _swap_body(lines, sections['subject_definitions'], definitions, document.separator)
        repairs.extend(layout_repairs)
        text = document.separator.join(lines)
        document = _document(text)
        lines = list(document.lines)
        sections = _sections(document)

    body = _section_text(document, 'detailed_description')
    if body and _SHOT.search(body):
        spans = _shot_spans(body)
        body_edits = []
        body_repairs = []
        deterministic = context.deterministic_speech
        for number, start, end in spans:
            shot = _shot_bounds(context, number)
            segment = body[start:end]
            if deterministic:
                new_segment, segment_repairs = _repair_segment_deterministic(
                    context, shot, number, segment, exact=correction_mode)
            else:
                new_segment, segment_repairs = _repair_segment(context, shot, number, segment, exact=correction_mode)
            if new_segment != segment:
                body_edits.append((start, end, new_segment))
            body_repairs.extend(segment_repairs)
        body = _apply_edits(body, body_edits)
        if not deterministic:
            voice_edits, voice_repairs = _repair_voice_numbers(context, body)
            body = _apply_edits(body, voice_edits)
            body_repairs.extend(voice_repairs)
        silence_edits, silence_repairs = _repair_silence(context, body)
        body = _apply_edits(body, silence_edits)
        body_repairs.extend(silence_repairs)
        repairs.extend(body_repairs)

    retention = _section_text(document, 'retention_analysis')
    retention_edits, retention_repairs = _repair_retention(retention)
    retention = _apply_edits(retention, retention_edits)
    repairs.extend(retention_repairs)

    summary = _section_text(document, 'summary')
    summary, summary_repairs = _repair_task_type(context, summary)
    repairs.extend(summary_repairs)

    _swap_body(lines, sections['detailed_description'], body, document.separator)
    _swap_body(lines, sections['retention_analysis'], retention, document.separator)
    _swap_body(lines, sections['summary'], summary, document.separator)
    rebuilt = document.separator.join(lines)
    candidate = rebuilt if repairs else prompt
    from .delivery_guard import repair_delivery
    candidate, delivery_repairs = repair_delivery(candidate, context, correction_mode=correction_mode)
    repairs.extend(Finding(code, 'repair', detail, section, shot)
                   for code, detail, section, shot in delivery_repairs)
    return candidate, tuple(_dedupe_findings(repairs))


# Explicit temporal notation only. Do not interpret arbitrary scene numbers as time.
_H3_TIME_LITERAL = r'(?:\d{1,2}:\d{1,2}(?:\.\d{1,3})?|\d{1,5}(?:\.\d{1,3})?)'
_H3_TIME_UNIT = r'(?:[ \t]*(?:seconds?|s)\b)?'
_H3_HEAD_TIME = re.compile(
    rf'^(?P<label>\[Shot\s+\d+\])\s*(?:At\s+)?(?P<t>{_H3_TIME_LITERAL})'
    rf'{_H3_TIME_UNIT}(?=\s*,)', re.I)
_H3_VOICE_AHEAD = r'(?=[ \t]*,?[ \t]*<Subject\s+\d+>[ \t]+\(S\d+\))'
_H3_SPEECH_RANGE = re.compile(
    rf'\b(?P<word>From|Between)[ \t]+(?P<a>{_H3_TIME_LITERAL}){_H3_TIME_UNIT}'
    rf'[ \t]+(?P<link>to|and)[ \t]+(?P<b>{_H3_TIME_LITERAL}){_H3_TIME_UNIT}'
    + _H3_VOICE_AHEAD, re.I)
_H3_SPEECH_AT = re.compile(
    rf'\bAt[ \t]+(?P<t>{_H3_TIME_LITERAL}){_H3_TIME_UNIT}' + _H3_VOICE_AHEAD, re.I)
_H3_SPEECH_ENDPOINT = re.compile(
    rf'\b(?:The[ \t]+)?(?:line|utterance|question|speech)[ \t]+'
    rf'(?:starts?|begins?|ends?|finishes?)[ \t]+at[ \t]+'
    rf'(?P<t>{_H3_TIME_LITERAL}){_H3_TIME_UNIT}(?![\d.:])(?=[ \t]*(?:[,;.!?]|$|and\b))', re.I)


def _h3_clock_literal(value):
    """Convert notation, never choose a new time or round an invalid value."""
    if ':' in value:
        minutes, seconds = value.split(':')
        if Decimal(seconds) >= 60:
            return None
        time = Decimal(minutes) * 60 + Decimal(seconds)
    else:
        time = Decimal(value)
    if not 0 <= time < 6000:
        return None
    return _mmss(time)


def _normalize_h3_time_notation(segment, number):
    """Normalize clearly identified cut/speech times before the existing strict checks.

    No spatial number, dialogue word, shot label, actual time, or reference changes.
    A genuinely missing/contradictory time still reaches the existing gate.
    """
    before = segment
    if segment.count('<d>') != segment.count('</d>'):
        return segment, []
    # A head match is before any dialogue; preserve all non-time prose.
    head = _H3_HEAD_TIME.match(segment)
    if head:
        clock = _h3_clock_literal(head['t'])
        if clock is not None:
            segment = head['label'] + ' At ' + clock + segment[head.end():]

    def range_repl(m):
        a, b = _h3_clock_literal(m['a']), _h3_clock_literal(m['b'])
        if a is None or b is None:
            return m[0]
        return f"{m['word']} {a} {m['link']} {b}"

    def single_repl(m):
        clock = _h3_clock_literal(m['t'])
        return m[0] if clock is None else m[0][:m.start('t')-m.start()] + clock

    pieces = re.split(r'(<d>.*?</d>)', segment, flags=re.S)
    for i in range(0, len(pieces), 2):
        pieces[i] = _H3_SPEECH_RANGE.sub(range_repl, pieces[i])
        pieces[i] = _H3_SPEECH_AT.sub(single_repl, pieces[i])
        pieces[i] = _H3_SPEECH_ENDPOINT.sub(single_repl, pieces[i])
    segment = ''.join(pieces)
    if segment == before:
        return segment, []
    return segment, [Finding('H3_TIME_NOTATION', 'repair',
        f'[Shot {number}]: normalized explicit seconds notation to MM:SS.mmm without changing its value',
        'detailed_description', number)]


def _explicit_speaker_names(segment, context, shot, number):
    """Disambiguate a proved Subject-only speaker from a listener named later.

    Do not rename a speaker, rebind a Subject/voice, or resolve ambiguous dialogue.
    Only add the canonical name to an already exact subject/voice/word binding.
    The existing identity checks run unchanged on the result.
    """
    edits, notes = [], []
    tags = _dialogue_tags(segment)
    for index, tag in enumerate(tags):
        window = _speaker_window(segment, tag['start'], tags[index-1]['end'] if index else 0)
        candidates = [e for e in _candidate_events(context, shot)
                      if _match_tag(tag, e) and _language(tag['language']).casefold() == _language(e.language).casefold()]
        if len(candidates) != 1:
            continue
        event = candidates[0]
        subject = context.subject_map().get(event.subject_number)
        voice = context.voice_numbers().get(event.actor_id)
        if not subject or not voice or subject.label != event.actor_label or subject.entity_id != event.actor_id:
            continue
        # Require the explicit speaker at the actual speech verb. A wrong name,
        # wrong voice, wrong Subject, or multi-actor clause is not rewritten.
        direct = re.search(rf'<Subject {subject.subject_number}>[ \t]+\(S{voice}\)[ \t]+', window)
        verb = _SPEECH_VERB.search(window)
        if direct is None or verb is None or direct.end() != verb.start():
            continue
        if len(_SUBJECT.findall(window)) != 1 or _PICTURE.search(window):
            continue
        labels = _label_pattern(context)
        if labels is None or labels.search(window[:verb.start()]):
            continue
        # Fix the actual paragraph-level ambiguity, not every Subject-only phrase.
        line_start = segment.rfind('\n', 0, tag['start']) + 1
        line_end = segment.find('\n', tag['end'])
        line = segment[line_start:len(segment) if line_end < 0 else line_end]
        names = {m.group(0) for m in labels.finditer(line)}
        if len(_SUBJECT.findall(line)) != 1 or len(names) != 1 or subject.label in names:
            continue
        if not labels.search(window[verb.end():]):
            continue
        pos = tag['start'] - len(window) + verb.start()
        edits.append((pos, pos, subject.label + ' '))
        notes.append(Finding('IDENTITY_EXPLICIT_SPEAKER_NAME', 'repair',
            f'{event.event_id}: made the already bound speaker {subject.label!r} explicit',
            'detailed_description', number))
    return _apply_edits(segment, edits), notes


def _repair_segment_deterministic(context, shot, number, segment, *, exact=False):
    """Repair only the machine montage notation; speech is already canonical.

    The deterministic assembler wrote every protected speech sentence from the
    contract, so no speaker, word, language, voice or interval is re-derived here.
    """
    edits, repairs = _repair_shots(context, segment, exact=exact)
    return _apply_edits(segment, edits), repairs


def _repair_segment(context, shot, number, segment, *, exact=False):
    """Repair one shot segment; every edit is local to the segment string."""
    segment, format_repairs = _normalize_h3_time_notation(segment, number)
    segment, identity_repairs = _explicit_speaker_names(segment, context, shot, number)
    tags = _dialogue_tags(segment)
    windows = [_speaker_window(segment, tag['start'],
                               tags[index - 1]['end'] if index else 0)
               for index, tag in enumerate(tags)]
    scratch = _Findings()
    identified = _identify_tags(context, shot, tags, windows, scratch, number)
    duplicates: set[int] = set()
    seen: set[str] = set()
    for index in range(len(tags)):
        event = identified.get(index)
        if event is None:
            continue
        if event.event_id in seen:
            duplicates.add(index)
        else:
            seen.add(event.event_id)
    edits = []
    repairs = []
    for index, tag in enumerate(tags):
        event = identified.get(index)
        if event is None:
            continue
        if index in duplicates:
            edits.append((tag['start'], tag['end'], ''))
            repairs.append(Finding('SPEECH_DUPLICATE_LINE', 'repair',
                                   f'{event.event_id}: removed the repeated identical line',
                                   'detailed_description', number))
            continue
        if _language(tag['language']).casefold() != _language(event.language).casefold() or \
                _normalise_dialogue(tag['text']) != _normalise_dialogue(event.text):
            edits.append((tag['start'], tag['end'],
                          f'<d>[{event.language}] {event.text}</d>'))
            repairs.append(Finding('SPEECH_RESTORE_TEXT', 'repair',
                                   f'{event.event_id}: restored the canonical language and words',
                                   'detailed_description', number))
        local, notes = _repair_voice_binding(segment, tag, windows[index], event, context)
        edits.extend(local)
        repairs.extend(notes)
        local, notes = _repair_speech_time(tag, windows[index], event, number)
        edits.extend(local)
        repairs.extend(notes)
    shots_edits, shots_repairs = _repair_shots(context, segment, exact=exact)
    edits.extend(shots_edits)
    repairs.extend(shots_repairs)
    return _apply_edits(segment, edits), format_repairs + identity_repairs + repairs


def _dedupe_findings(findings):
    seen = set()
    result = []
    for item in findings:
        key = (item.code, item.detail, item.section, item.shot)
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def _retention_information_preserved(before, after):
    old = _section_text(_document(before), 'retention_analysis').splitlines()
    new = _section_text(_document(after), 'retention_analysis').splitlines()
    counts = Counter(new)
    for line in old:
        if counts[line]:
            counts[line] -= 1
            continue
        if old.count(line) > 1 and line in new:
            continue
        match = re.match(r'^\s*<(?:Subject|Picture|Video|Audio)\s+\d+>[^:\n]*:\s*'
                         r'[a-z_]+\b\s*[-–—]?\s*(.*)', line, re.I)
        if match:
            detail = re.sub(r'^appearance only\s*;\s*', '', match.group(1).strip(), flags=re.I)
            if detail and detail not in '\n'.join(new):
                return False
    return True


def _finalize_correction(prompt, context):
    """Normalize identities, restore speech, validate, repair, revalidate.

    The identity transaction is applied atomically as a whole before the
    correction loop, so a Subject permutation is never split into independent
    digit edits by SequenceMatcher.
    """
    if not prompt.strip() or not context.complete:
        raise FinalPromptError('empty prompt or incomplete protected source')
    text = prompt
    repairs = []
    identity_report = None
    if getattr(context, 'subjects', ()):
        text, identity_report = normalize_identities(text, context)
        repairs.extend(_identity_repair_findings(identity_report))
    if context.deterministic_speech:
        from .speech_assembly import expand_speech_slots
        before_speech = text
        text, _ = expand_speech_slots(text, context)
        if text != before_speech:
            for kind, a, b, c, d in SequenceMatcher(
                    None, before_speech, text, autojunk=False).get_opcodes():
                if kind != 'equal':
                    repairs.append(Finding('SPEECH_RESTORE_PROTECTED', 'repair',
                                           f'old={before_speech[a:b]!r}; new={text[c:d]!r}; source=protected speech events',
                                           'detailed_description'))
    seen = set()
    def accept(current, trial, *, retention=False):
        if context.deterministic_speech:
            protected = r'<d>.*?</d>|<scenetrans>|<cutoff>'
            if re.findall(protected, current, re.S) != re.findall(protected, trial, re.S):
                return None
        if not retention and _section_text(_document(current), 'retention_analysis') != _section_text(_document(trial), 'retention_analysis'):
            return None
        if not _retention_information_preserved(current, trial):
            return None
        prior = validate_final_prompt(current, context)
        after = validate_final_prompt(trial, context)
        def keys(report):
            return Counter((f.code, f.section, f.shot, f.detail) for f in report.findings)
        removed = keys(prior) - keys(after)
        if not removed or keys(after) - keys(prior):
            return None
        return list(removed.elements())

    for _ in range(3):
        if text in seen:
            break
        seen.add(text)
        changed = False
        # A transferred Picture row and its owner update are one operation.
        from .delivery_guard import _parts, _repair_audio_reference, _repair_scoped_retention, _spec
        parts, spec = _parts(text), _spec(context)
        if parts is not None and spec is not None:
            audio_notes = []
            _repair_audio_reference(parts, spec['transport'], audio_notes)
            if audio_notes:
                document = _document(text)
                lines = list(document.lines)
                sections = _sections(document)
                for field in reversed(HEADINGS):
                    if parts[field] != _section_text(document, field).strip():
                        _swap_body(lines, sections[field], parts[field], document.separator)
                trial = document.separator.join(lines)
                removed = accept(text, trial, retention=True)
                if removed is not None:
                    for code, detail, section, shot in audio_notes:
                        old_value = _section_text(document, section) if section else ''
                        new_value = _section_text(_document(trial), section) if section else ''
                        repairs.append(Finding(code, 'repair',
                            f'old={old_value!r}; new={new_value!r}; source={detail}', section, shot))
                    text = trial
                    changed = True
        skip = 0
        for _row in range(2 * len(text.splitlines())):
            parts, spec = _parts(text), _spec(context)
            if parts is None or spec is None:
                break
            notes = _repair_scoped_retention(parts, context, spec, correction_mode=True, single=True, skip=skip)
            if not notes:
                break
            document = _document(text)
            lines = list(document.lines)
            _swap_body(lines, _sections(document)['retention_analysis'], parts['retention_analysis'], document.separator)
            trial = document.separator.join(lines)
            removed = accept(text, trial, retention=True)
            if removed is None:
                skip += 1
                continue
            old_value = _section_text(document, 'retention_analysis')
            new_value = _section_text(_document(trial), 'retention_analysis')
            code, detail, section, shot = notes[0]
            repairs.append(Finding(code, 'repair', f'old={old_value!r}; new={new_value!r}; source={detail}', section, shot))
            text = trial
            skip = 0
            changed = True
        before = validate_final_prompt(text, context)
        proposed, proposed_repairs = repair_final_prompt(text, context, before.findings, correction_mode=True)
        if proposed == text:
            break
        # Accept a proven atomic proposal as a whole first. In particular a
        # canonical Subject permutation is one operation, not a set of digit edits.
        removed_whole = accept(text, proposed)
        if removed_whole is not None:
            for code, section, shot, _detail in sorted(removed_whole, key=str):
                repairs.append(Finding(code, 'repair',
                    f'source=protected packet', section, shot))
            text = proposed
            changed = True
            continue
        old_lines = text.splitlines(keepends=True)
        new_lines = proposed.splitlines(keepends=True)
        edits = [op for op in SequenceMatcher(None, old_lines, new_lines, autojunk=False).get_opcodes()
                 if op[0] != 'equal']
        for _, i, j, a, b in reversed(edits):
            if j - i > 1 or b - a > 1:
                continue
            old, new = ''.join(old_lines[i:j]), ''.join(new_lines[a:b])
            chunks = [(0, len(old), new)]
            if j - i == 1 and b - a == 1:
                old_tokens = re.findall(r'\s+|\S+', old)
                new_tokens = re.findall(r'\s+|\S+', new)
                chunks = [(sum(map(len, old_tokens[:x])), sum(map(len, old_tokens[:y])),
                           ''.join(new_tokens[u:v])) for tag, x, y, u, v in
                          SequenceMatcher(None, old_tokens, new_tokens, autojunk=False).get_opcodes()
                          if tag != 'equal']
            for x, y, replacement in reversed(chunks):
                current = ''.join(old_lines)
                candidate_line = old[:x] + replacement + old[y:]
                trial_lines = old_lines[:i] + [candidate_line] + old_lines[j:]
                trial = ''.join(trial_lines)
                removed = accept(current, trial)
                if removed is None:
                    continue
                for code, section, shot, _detail in sorted(removed, key=str):
                    repairs.append(Finding(code, 'repair',
                        f'old={old[x:y]!r}; new={replacement!r}; source=protected packet', section, shot))
                old_lines = trial_lines
                old = candidate_line
                changed = True
        text = ''.join(old_lines)
        if not changed:
            break
    final = validate_final_prompt(text, context)
    document = _document(text)
    if [name for _, name in document.headings] != list(HEADINGS):
        raise FinalPromptError('the six-field prompt structure cannot be restored')
    unresolved_identity = _identity_unresolved_findings(identity_report)
    if unresolved_identity:
        extra = [item for item in unresolved_identity
                 if not any(existing.code == item.code and existing.detail == item.detail
                            for existing in final.findings)]
        if extra:
            final = replace(final, findings=tuple(final.findings) + tuple(extra))
    remaining = any(f.critical or f.severity == 'repair' for f in final.findings)
    status = ('PARTIALLY_REPAIRED' if remaining else
              'UNVERIFIED' if final.unverified else
              'REPAIRED' if repairs else 'PASS')
    return text, replace(final, status=status, repairs=tuple(repairs),
                         words=len(text.split()),
                         identity_normalization=identity_report)


def finalize_h3_prompt(prompt: str, packet, *, allow_draft: bool = False,
                       correction_mode: bool = False) -> tuple[str, FinalPromptReport]:
    """Validate, normalize identities, restore speech, repair, revalidate."""
    context = prompt_context(packet)
    text = prompt if isinstance(prompt, str) else ''
    if correction_mode:
        return _finalize_correction(text, context)
    identity_report = None
    if getattr(context, 'subjects', ()) and text.strip():
        # Canonical identity normalization runs before deterministic speech so
        # restored speech can never disagree with the document dictionary.
        text, identity_report = normalize_identities(text, context)
    if context.deterministic_speech and text.strip():
        # Deterministic assembly is part of the gate: the protected typed events
        # always reach their canonical form, and the operation is idempotent.
        from .speech_assembly import expand_speech_slots
        text, _ = expand_speech_slots(text, context)
    first = validate_final_prompt(text, context)
    repaired, repairs = repair_final_prompt(text, context, first.findings)
    identity_repairs = tuple(_identity_repair_findings(identity_report))
    if identity_repairs:
        repairs = identity_repairs + tuple(repairs)
    if context.deterministic_speech and repaired.strip():
        # The gate may have inserted non-speech sentences around the protected block.
        # Normalise the machine speech constructs once more so the emitted prompt is
        # already in its fixed point: compiling it again changes nothing.
        from .speech_assembly import expand_speech_slots
        repaired, _ = expand_speech_slots(repaired, context)
    final = validate_final_prompt(repaired, context)
    unresolved_identity = _identity_unresolved_findings(identity_report)
    if unresolved_identity:
        extra = [item for item in unresolved_identity
                 if not any(existing.code == item.code and existing.detail == item.detail
                            for existing in final.findings)]
        if extra:
            final = replace(final, findings=tuple(final.findings) + tuple(extra))
    remaining = [item for item in final.findings if item.critical or
                 (context.delivery_spec_json and item.severity == 'repair')]
    if remaining:
        if allow_draft and text.strip() and context.complete:
            return repaired, replace(final, repairs=repairs,
                                     status='DRAFT_NEEDS_CORRECTION',
                                     words=len(repaired.split()),
                                     identity_normalization=identity_report)
        detail = '; '.join(f'{item.code}: {item.detail}' for item in remaining)
        raise FinalPromptError('the finished H3 prompt cannot be passed to MiniMax H3: ' + detail)
    findings = _Findings()
    findings.items = list(final.findings)
    findings.notes = list(final.notes)
    findings.unverified = list(final.unverified)
    status = _status_after_repair(findings, repairs)
    return repaired, replace(final, repairs=repairs, status=status,
                             words=len(repaired.split()),
                             identity_normalization=identity_report)


def looks_like_final_prompt(text: str) -> bool:
    """True when a response is a finished six-field prompt, not a structured answer."""
    if not isinstance(text, str):
        return False
    value = text.lstrip('\ufeff \t\r\n')
    if value.startswith('{'):
        return False
    found = sum(1 for heading in HEADINGS if re.search(rf'(?m)^\s*{heading}\s*:', value))
    return found >= 4
