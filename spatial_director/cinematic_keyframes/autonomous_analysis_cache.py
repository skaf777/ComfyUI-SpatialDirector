"""Persistent Stage 2A card cache, separate from the director response cache."""
import hashlib
import json
from pathlib import Path

from . import director_cache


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
