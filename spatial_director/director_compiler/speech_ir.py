"""Typed Speech IR: the protected, machine-readable form of the authored speech.

The IR is serialized into the existing ``delivery_spec`` of the Semantic Fact
Contract, so it travels inside ``PromptContract.to_json()`` and therefore inside
the contract hash and the packet id.  Changing one word, one actor, one voice
binding or one millisecond changes the digest.

Nothing here measures the scene, projects a frame or reads prose.  The values
come from ``FactRegistry.speech`` (the authored, adapted-timing records) and from
the identity registry of the same Render (the canonical Subject/Picture binding).
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation

SPEECH_IR_VERSION = 1
SPEECH_IR_KEY = 'speech_ir_version'

_INVALID = 'SPEECH_IR_INVALID'


class SpeechIRError(ValueError):
    """The protected speech IR is missing, damaged or contradictory."""


def _decimal(value):
    try:
        number = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return number if number.is_finite() else None


def _normalise_text(value):
    return ' '.join(str(value or '').split())


def _identities(registry, card):
    """entity_id -> (label, subject_number, picture_number) from the same Render.

    The Subject/Picture binding comes from the RCS identity rows, which are the
    canonical assignments; the label falls back to the registry entity.
    """
    by_label = {}
    for identity in getattr(card, 'identities', ()) or ():
        by_label[str(identity.label).casefold()] = identity
    found = {}
    for entity in getattr(registry, 'entities', ()) or ():
        identity = by_label.get(str(entity.label).casefold())
        if identity is None or identity.subject_number is None:
            continue
        found[entity.source_id] = (entity.label, int(identity.subject_number),
                                  None if identity.picture_number is None
                                  else int(identity.picture_number))
    return found


def _addressee_by_label(registry, label):
    text = str(label or '').strip()
    if not text:
        return None
    wanted = text.casefold()
    for entity in registry.entities:
        if str(entity.label).casefold() == wanted:
            return entity
    return None


def speech_ir_events(registry, card) -> list[dict]:
    """Serialize the authored speech records into the protected event array."""
    records = tuple(getattr(registry, 'speech', ()) or ())
    if not records:
        return []
    identities = _identities(registry, card)
    parsed = tuple(getattr(card, 'speech', ()) or ())
    aligned = len(parsed) == len(records)
    events = []
    for index, record in enumerate(records):
        binding = identities.get(record.actor_id)
        if binding is None:
            raise SpeechIRError(
                f'{_INVALID}: speech actor {record.actor_id!r} has no Subject/Picture binding '
                'in the identity registry')
        label, subject_number, picture_number = binding
        if record.picture != picture_number and picture_number is not None:
            raise SpeechIRError(
                f'{_INVALID}: {record.event_id} carries Picture {record.picture} but '
                f'{record.actor_id!r} is bound to <Picture {picture_number}>')
        source = parsed[index] if aligned else None
        target_ids = record.addressee_ids
        addressee = (registry.entity_map().get(target_ids[0]) if len(target_ids) == 1 else
                     _addressee_by_label(registry, getattr(source, 'addressee', None))
                     if not target_ids and source is not None else None)
        events.append({
            'event_id': str(record.event_id),
            'actor_id': str(record.actor_id),
            'actor_label': str(label),
            'subject_number': subject_number,
            'picture_number': picture_number,
            'language': str(record.language),
            'text': str(record.text),
            'start_s': f'{Decimal(record.start_s):.3f}',
            'end_s': f'{Decimal(record.end_s):.3f}',
            'addressee_id': addressee.source_id if addressee is not None else None,
            'addressee_ids': list(target_ids) if target_ids else ([addressee.source_id] if addressee else []),
            'addressee_label': str(addressee.label) if addressee is not None else None,
            'addressee_number': (identities.get(addressee.source_id, (None, None, None))[1]
                                 if addressee is not None else None),
        })
    return events


def speech_ir_document(registry, card) -> dict:
    """The protected speech block of the delivery spec."""
    return {
        SPEECH_IR_KEY: SPEECH_IR_VERSION,
        'speech_complete': bool(getattr(registry, 'speech_complete', True)),
        'speech_events': speech_ir_events(registry, card),
    }


def is_typed_speech_spec(spec) -> bool:
    return isinstance(spec, dict) and spec.get(SPEECH_IR_KEY) == SPEECH_IR_VERSION


def _subject_map(subjects):
    """entity_id -> CanonicalSubject for a tuple or an already keyed mapping."""
    if isinstance(subjects, dict):
        return {getattr(item, 'entity_id', key): item for key, item in subjects.items()}
    return {item.entity_id: item for item in subjects}


def deserialize_typed_speech(events, subjects, *, duration_s=None):
    """Rebuild the canonical speech tuples from the protected event array.

    Every protected field is checked against the resolved identity registry; a
    value that does not match stops the compilation instead of being repaired.
    """
    from .final_validation import CanonicalSpeech

    known = _subject_map(subjects)
    if not isinstance(events, (list, tuple)):
        raise SpeechIRError(f'{_INVALID}: speech_events must be an array')
    result = []
    used: set[str] = set()
    for raw in events:
        if not isinstance(raw, dict):
            raise SpeechIRError(f'{_INVALID}: every speech event must be an object')
        event_id = raw.get('event_id')
        if not isinstance(event_id, str) or not event_id.strip():
            raise SpeechIRError(f'{_INVALID}: speech event without an event_id')
        if event_id in used:
            raise SpeechIRError(f'{_INVALID}: duplicate speech event_id {event_id!r}')
        used.add(event_id)
        actor_id = raw.get('actor_id')
        if not isinstance(actor_id, str) or not actor_id.strip():
            raise SpeechIRError(f'{_INVALID}: {event_id} names no actor_id')
        subject = known.get(actor_id)
        if subject is None:
            raise SpeechIRError(f'{_INVALID}: {event_id} names unknown actor {actor_id!r}')
        declared_subject = raw.get('subject_number')
        if declared_subject is not None and int(declared_subject) != subject.subject_number:
            raise SpeechIRError(
                f'{_INVALID}: {event_id} declares <Subject {declared_subject}> but '
                f'{actor_id!r} is <Subject {subject.subject_number}>')
        declared_picture = raw.get('picture_number')
        if declared_picture is not None and subject.picture_number is not None \
                and int(declared_picture) != subject.picture_number:
            raise SpeechIRError(
                f'{_INVALID}: {event_id} declares <Picture {declared_picture}> but '
                f'{actor_id!r} is bound to <Picture {subject.picture_number}>')
        declared_label = raw.get('actor_label')
        if declared_label is not None and str(declared_label).strip():
            if _normalise_text(declared_label).casefold() != \
                    _normalise_text(subject.label).casefold():
                raise SpeechIRError(
                    f'{_INVALID}: {event_id} names actor_label {declared_label!r} but '
                    f'{actor_id!r} is canonically {subject.label!r}')
        language = raw.get('language')
        if not isinstance(language, str) or not language.strip():
            raise SpeechIRError(f'{_INVALID}: {event_id} has no language')
        text = raw.get('text')
        if not isinstance(text, str) or not text.strip():
            raise SpeechIRError(f'{_INVALID}: {event_id} has no spoken words')
        start = _decimal(raw.get('start_s'))
        end = _decimal(raw.get('end_s'))
        if start is None or end is None:
            raise SpeechIRError(f'{_INVALID}: {event_id} has an unreadable interval')
        if not Decimal('0') <= start < end:
            raise SpeechIRError(f'{_INVALID}: {event_id} violates 0 <= start < end')
        if duration_s is not None and end > duration_s:
            raise SpeechIRError(
                f'{_INVALID}: {event_id} ends at {end} s, after the take duration '
                f'{duration_s} s')
        addressee_id = raw.get('addressee_id')
        target_ids = raw.get('addressee_ids', [addressee_id] if addressee_id else [])
        if (not isinstance(target_ids, list) or
                any(not isinstance(item, str) or item not in known or item == actor_id for item in target_ids) or
                len(target_ids) != len(set(target_ids))):
            raise SpeechIRError(f'{_INVALID}: {event_id} has invalid addressee_ids {target_ids!r}')
        if addressee_id and target_ids != [addressee_id]:
            raise SpeechIRError(f'{_INVALID}: {event_id} addressee_id and addressee_ids disagree')
        addressee = None
        if addressee_id:
            if not isinstance(addressee_id, str):
                raise SpeechIRError(f'{_INVALID}: {event_id} has an invalid addressee')
            addressee = known.get(addressee_id)
            if addressee is None:
                raise SpeechIRError(
                    f'{_INVALID}: {event_id} names unknown addressee {addressee_id!r}')
            if addressee.entity_id == actor_id:
                raise SpeechIRError(f'{_INVALID}: {event_id} addresses its own speaker')
        result.append(CanonicalSpeech(
            event_id=event_id,
            actor_id=actor_id,
            actor_label=subject.label,
            subject_number=subject.subject_number,
            picture_number=subject.picture_number,
            language=_normalise_text(language),
            text=text,
            start_s=start,
            end_s=end,
            addressee_id=addressee.entity_id if addressee is not None else None,
            addressee_label=addressee.label if addressee is not None else None,
            addressee_number=addressee.subject_number if addressee is not None else None,
            addressee_ids=tuple(target_ids)))
    return tuple(result)
