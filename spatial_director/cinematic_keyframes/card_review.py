"""User corrections and explicit retries for one autonomous gallery card."""
import copy
import json
import re
import uuid

from . import autonomous_analysis as analysis, autonomous_analysis_cache as cache, library


def editable_document(card, entry, state):
    key = entry.get('key', '')
    if not re.fullmatch(r'[0-9a-f]{64}', key):
        return None
    document, _ = cache.read(key)
    if document is not None:
        return document
    raw = cache.read_raw(key)
    if not raw or raw['image_sha256'] != card['sha256'] or raw['context_hash'] != state['context_hash']:
        return None
    candidate = None
    for text in (raw.get('response'), raw.get('original_response')):
        if not isinstance(text, str):
            continue
        try:
            doc = json.loads(re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$', '', text.strip(), flags=re.I))
            doc = analysis.normalize_response(doc, state['characters'])
            if isinstance(doc, dict) and isinstance(doc.get('subjects'), list) and all(isinstance(s, dict) for s in doc['subjects']):
                if candidate is None:
                    candidate = doc
                return analysis.validate(doc, state['characters'], state['bindings'])
        except (ValueError, TypeError):
            continue
    return candidate


def assign(document, changes, state):
    if not isinstance(changes, list) or not changes:
        raise ValueError('Select a character for a person in this photo.')
    names = {c['char_id'] for c in state['characters'] if c.get('char_id')}
    pictures = analysis.identity_map(state['characters'], state['bindings'])
    doc = copy.deepcopy(document)
    if not isinstance(doc.get('continuity'), dict) or not isinstance(doc.get('uncertainties'), list):
        raise ValueError('The photo description is incomplete. Use RETRY PHOTO to request it again.')
    for entries in (doc.get('relationships'), *(doc['continuity'].get(k) for k in ('costume', 'props', 'contact_points'))):
        if not isinstance(entries, list):
            raise ValueError('The photo description is incomplete. Use RETRY PHOTO to request it again.')
    subjects = doc['subjects']
    original_ids = [s.get('char_id') for s in subjects]
    edited, remap = set(), {}
    for change in changes:
        if not isinstance(change, dict):
            raise ValueError('Invalid subject selection.')
        index, char_id = change.get('subject'), change.get('char_id')
        if type(index) is not int or not 0 <= index < len(subjects) or index in edited:
            raise ValueError('Invalid subject selection.')
        if not isinstance(char_id, str) or char_id not in names:
            raise ValueError('Choose a character from the current scene.')
        refs = pictures.get(char_id, set())
        if len(refs) > 1:
            raise ValueError('This character has conflicting reference pictures. Check the scene bindings.')
        old = original_ids[index]
        if isinstance(old, str) and old and original_ids.count(old) == 1:
            remap[old] = char_id
        subjects[index].update(char_id=char_id, picture=next(iter(refs), None),
                               identity_status='CONFIRMED', identity_confidence=1.0, identity_source='user')
        edited.add(index)
    if all(s.get('char_id') for s in subjects):
        # A manual name does not tell us who owned an unlabelled prop or contact.
        continuity = doc.get('continuity', {})
        for field in ('relationships', 'costume', 'props', 'contact_points'):
            group = doc if field == 'relationships' else continuity
            retained = []
            for item in group.get(field, []):
                if (isinstance(item, dict) and item.get('char_id') is None
                        and item.get('participant_ids') in (None, [])
                        and isinstance(item.get('description'), str) and item['description'].strip()):
                    doc['uncertainties'].append(f"{field} (original observation, participant unspecified): {item['description']}")
                else:
                    retained.append(item)
            group[field] = retained
    if remap:
        continuity = doc.get('continuity', {})
        for group in [doc.get('relationships', []), *[continuity.get(k, []) for k in ('costume','props','contact_points')]]:
            for item in group:
                if not isinstance(item, dict):
                    continue
                if isinstance(item.get('char_id'), str):
                    item['char_id'] = remap.get(item['char_id'], item['char_id'])
                if isinstance(item.get('participant_ids'), list):
                    item['participant_ids'] = [remap.get(p, p) for p in item['participant_ids']]
        if isinstance(continuity.get('screen_order'), list):
            continuity['screen_order'] = [remap.get(p, p) if isinstance(p, str) else p for p in continuity['screen_order']]
    return analysis.validate(doc, state['characters'], state['bindings'])


def apply(payload):
    name = library.check_library_name(payload.get('library'))
    with library._lock(name):
        if name in cache.ACTIVE_LIBRARIES:
            raise ValueError('Wait for the current photo analysis to finish.')
        manifest = library.load_manifest(name)
        card = library.find_card(manifest, payload.get('card_id'))
        state = cache.read_state(name)
        if not card or not state or state['context_hash'] != payload.get('context_hash'):
            raise ValueError('The gallery or analysis context has changed. Reload the gallery.')
        entry = state['cards'].get(card['card_id'], {})
        if (entry.get('image_sha256') != card['sha256'] or entry.get('key') != payload.get('key')
                or not library.verify_card_file(name, card)[0]):
            raise ValueError('This photo has changed. Reload the gallery.')
        action = payload.get('action')
        document = None
        if action == 'assign':
            source = editable_document(card, entry, state)
            if source is None or cache.digest(source) != payload.get('source_hash'):
                raise ValueError('The description has changed. Reload the gallery.')
            document = assign(source, payload.get('assignments'), state)
        elif action != 'retry':
            raise ValueError('Unknown photo review action.')
        scope = state.get('review_scope', state['context_hash'])
        card.setdefault('autonomous_reviews', {})[scope] = uuid.uuid4().hex
        key = cache.review_key(card, scope)
        if document is not None:
            cache.write(key, document)
        manifest['content_revision'] += 1
        library.save_manifest(name, manifest)
        entry.update(key=key, status='ANALYZED' if document is not None else 'PENDING', reason='', attempts=0)
        state['phase'] = 'UPDATE'
        cache.write_state(state)
