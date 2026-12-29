"""Workflow-local photo substitutions in a Keyframe Control V2 timeline."""
import copy
import json
from dataclasses import replace

from . import autonomous, library
from .contracts import canonical_json, sha256_text


def editor_context(manifest, take_identity, originals):
    cards = [{'id': c['card_id'], 'code': c['code'], 'sha256': c['sha256']}
             for c in library.enabled_cards(manifest)]
    return {'scope': sha256_text(canonical_json([manifest['library_id'], take_identity, originals])),
            'cards': cards, 'originals': originals}


def selected_cards(text, editor, manifest):
    if not text:
        return {}
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError('Invalid photo replacements. Reset the selection in Keyframe Control.')
    if data.get('scope') != editor['scope']:
        return {}
    choices = data.get('choices')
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
