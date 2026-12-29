"""Persistent Stage 2A card cache, separate from the director response cache."""
import hashlib
import json
import sys
from pathlib import Path

from . import director_cache

ACTIVE_LIBRARIES = set()


def digest(value):
    return hashlib.sha256(director_cache.canonical_bytes(value)).hexdigest()


def root():
    return director_cache._default_cache_dir().parent / 'autonomous_analysis_v1'


def read(key):
    path = root() / 'cards' / (key + '.json')
    try:
        entry = json.loads(path.read_text(encoding='utf-8'))
        if entry['key'] != key or entry['checksum'] != digest(entry['analysis']):
            return None, 'integrity mismatch'
        return entry['analysis'], ''
    except FileNotFoundError:
        return None, 'new image or changed analysis context'
    except (OSError, ValueError, TypeError, KeyError):
        return None, 'corrupt cache entry'


def write(key, analysis):
    director_cache.atomic_write_json(root() / 'cards' / (key + '.json'),
                                     {'key': key, 'checksum': digest(analysis), 'analysis': analysis})


def lock(key):
    return director_cache._key_lock('stage2a:' + key)


def review_key(card, context_hash):
    revision = card.get('autonomous_reviews', {}).get(context_hash)
    if revision:
        return digest(['card_review_v1', card['card_id'], card['sha256'], context_hash, revision])
    return None


def review_scope(context):
    return digest({**context, 'options': {**context['options'], 'thinking': 'OFF'}})


def photo_context(library_id, context):
    """Keep photo keys independent of the prompt seed, including pre-upgrade reviews and retries."""
    options = context['options']
    neutral = {**context, 'options': {**options, 'seed': 0}}
    scope = review_scope(neutral)
    directory = root() / 'photo_namespaces' / digest(library_id)
    path = directory / (scope + '.json')
    with director_cache._key_lock(str(path)):
        try:
            namespace_seed = json.loads(path.read_text(encoding='utf-8'))['seed']
        except FileNotFoundError:
            # Old catalogs and manual review keys include their original seed. Keep
            # that namespace only when the old state or catalog matches this context.
            namespace_seed = 0
            if options['seed'] != 0:
                previous = read_state(library_id) or {}
                legacy_hash = digest(context)
                legacy_catalog = root() / 'catalogs' / digest(library_id) / (legacy_hash + '.json')
                if (previous.get('context_hash') == legacy_hash or
                        previous.get('review_scope') == review_scope(context) or legacy_catalog.is_file()):
                    namespace_seed = options['seed']
            director_cache.atomic_write_json(path, {'seed': namespace_seed})
    if type(namespace_seed) is not int:
        raise ValueError('Invalid photo cache namespace')
    return {**context, 'options': {**options, 'seed': namespace_seed}}


def raw_path(key):
    return root() / 'raw_failed' / (key + '.json')


def read_raw(key):
    try:
        value = json.loads(raw_path(key).read_text(encoding='utf-8'))
        return value if (isinstance(value, dict) and isinstance(value.get('response'), str)
                         and value.get('key') == key and value.get('checksum') == digest(value['response'])) else None
    except (OSError, ValueError, TypeError):
        return None


def write_raw(key, context_hash, card, response, reason, attempts):
    previous = read_raw(key)
    if previous and previous.get('context_hash') != context_hash:
        previous = None
    original = previous.get('original_response', previous['response']) if previous else response
    director_cache.atomic_write_json(raw_path(key), {
        'key': key, 'context_hash': context_hash, 'card_id': card['card_id'],
        'code': card['code'], 'image_sha256': card['sha256'], 'response': response,
        'original_response': original,
        'original_checksum': previous.get('original_checksum', digest(original)) if previous else digest(original),
        'original_truncated': (previous.get('original_truncated', False) if previous
                               else reason == 'model response was truncated'),
        'checksum': digest(response), 'reason': reason, 'attempts': attempts,
    })


def state_path(library_id):
    return root() / 'state' / (digest(library_id) + '.json')


def read_state(library_id):
    try:
        with director_cache._key_lock('stage2a-state:' + library_id):
            value = json.loads(state_path(library_id).read_text(encoding='utf-8'))
        return value if value.get('library_id') == library_id else None
    except (OSError, ValueError, TypeError):
        return None


def write_state(state):
    with director_cache._key_lock('stage2a-state:' + state['library_id']):
        director_cache.atomic_write_json(state_path(state['library_id']), state)
    server = sys.modules.get('server')
    instance = getattr(getattr(server, 'PromptServer', None), 'instance', None)
    if instance is not None:
        instance.send_sync('spatialdirector-autonomous-analysis', {
            'library_id': state['library_id'], 'context_hash': state['context_hash'],
            'node_id': state.get('node_id'), 'phase': state.get('phase')})
