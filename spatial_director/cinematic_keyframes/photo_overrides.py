"""Workflow-local photo substitutions in a Keyframe Control V2 timeline."""
import copy
import json
from dataclasses import replace

from . import autonomous, library
from .contracts import canonical_json, sha256_text


def choice_scope(library_id, take_identity, originals):
    return sha256_text(canonical_json([library_id, take_identity, originals]))


def editor_context(manifest, take_identity, originals):
    cards = [{'id': c['card_id'], 'code': c['code'], 'sha256': c['sha256']}
             for c in library.enabled_cards(manifest)]
    return {'scope': choice_scope(manifest['library_id'], take_identity, originals),
            'cards': cards, 'originals': originals, 'batch_first_number': library.batch_first_number(manifest)}


def storyboard_editor(manifest, take, slots):
    return editor_context(manifest, [take, slots], [slot['card_uuid'] for slot in slots])


def selected_cards(text, editor, manifest):
    if not text:
        return {}
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError('Invalid photo replacements. Reset the selection in Keyframe Control.')
    if data.get('scope') != editor['scope']:
        return {}
    return resolve_choices(data.get('choices'), editor, manifest)


def resolve_choices(choices, editor, manifest):
    if not isinstance(choices, dict):
        raise ValueError('Invalid photo replacement list.')
    if not choices:
        return {}
    name = manifest['library_id']
    available = {c['id']: c for c in editor['cards']}
    current = {c['card_id']: c for c in library.enabled_cards(library.copy_manifest_for_runtime(name))}
    result = {}
    for key, choice in choices.items():
        if not key.isascii() or not key.isdigit() or str(int(key)) != key or int(key) >= len(editor['originals']):
            raise ValueError('The selected keyframe no longer belongs to this timeline.')
        card = available.get(choice['id']) if isinstance(choice, dict) and isinstance(choice.get('id'), str) else None
        live = current.get(card['id']) if card else None
        if (not live or live['code'] != card['code'] or live['sha256'] != card['sha256']
                or choice.get('sha256') != card['sha256']):
            raise ValueError('The replacement photo has changed or is disabled. Choose a photo again.')
        ok, reason = library.verify_card_file(name, live)
        if not ok:
            raise ValueError(f"{card['code']}: {reason}")
        result[int(key)] = card
    return result


def autonomous_packet(packet, overrides):
    originals = [g['card_uuid'] for g in packet['guides']]
    editor = editor_context(packet['manifest'], [packet['take_context'], packet['timeline_sha256']], originals)
    if 'photo_plan' in packet:
        plan = packet['photo_plan']
        slots = plan.get('slots') if isinstance(plan, dict) else None
        if not isinstance(slots, list) or len(slots) != len(originals) or plan.get('library_id') != packet['manifest']['library_id']:
            raise ValueError('Storyboard photo plan does not match the guide list.')
        available = {c['id']: c['code'] for c in editor['cards']}
        for slot, guide in zip(slots, packet['guides']):
            if (not isinstance(slot, dict) or not isinstance(slot.get('card_uuid'), str)
                    or slot['card_uuid'] not in available or slot.get('code') != available[slot['card_uuid']]
                    or slot.get('frame') != guide['frame_index']
                    or any(slot.get(k) != guide[k] for k in ('shot_id', 'time_s', 'role'))):
                raise ValueError('Storyboard photo position or original photo is inconsistent.')
        baseline = storyboard_editor(packet['manifest'], packet['take_context'], slots)
        if plan.get('scope') != baseline['scope']:
            raise ValueError('Storyboard photo choices belong to a different take or plan.')
        # A saved override from the old, downstream-only selector must never
        # attach a different photo behind the writer's back.
        legacy = selected_cards(overrides, editor, packet['manifest'])
        if any(originals[i] != card['id'] for i, card in legacy.items()):
            raise ValueError('Previous PHOTO selection: confirm the replacement in Vision Director and run again.')
        return packet, dict(baseline, source='director')
    changes = selected_cards(overrides, editor, packet['manifest'])
    if changes:
        timeline = copy.deepcopy(packet['timeline'])
        keys = [key for shot in timeline['shots'] for key in shot['keyframes']]
        for index, card in changes.items():
            keys[index]['card_id'] = card['code']
        packet = {**packet, 'timeline': timeline, 'shots': timeline['shots'],
                  'timeline_sha256': sha256_text(canonical_json(timeline)),
                  'guides': autonomous.resolve_autonomous_cards(timeline, packet['manifest'])}
    return packet, editor


def shot_bindings(packet, overrides, debug_data):
    bindings = packet.bindings
    originals = [b.card_uuid for b in bindings.bindings]
    identity = [bindings.storyboard_sha256, [b.as_dict() for b in bindings.bindings], sha256_text(debug_data)]
    editor = editor_context(packet.manifest, identity, originals)
    changes = selected_cards(overrides, editor, packet.manifest)
    if changes:
        entries = list(bindings.bindings)
        for index, card in changes.items():
            entries[index] = replace(entries[index], card_id=card['code'], card_uuid=card['id'],
                                     image_sha256=card['sha256'], reason='Photo selected in Keyframe Control')
        bindings = replace(bindings, bindings=entries)
    return bindings, editor
