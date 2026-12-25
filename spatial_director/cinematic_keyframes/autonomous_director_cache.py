"""Integrity-checked Stage 2B storage; separate from visual analysis."""
import json

from . import autonomous_analysis_cache, director_cache


def root():
    return director_cache._default_cache_dir().parent / 'autonomous_director_v1'


def digest(value):
    return autonomous_analysis_cache.digest(value)


def read(key):
    try:
        value = json.loads((root() / 'plans' / (key + '.json')).read_text(encoding='utf-8'))
        if value['key'] != key or value['checksum'] != digest(value['result']):
            return None
        return value['result']
    except (OSError, ValueError, TypeError, KeyError):
        return None


def write(kind, key, result):
    path = root() / kind / (key + '.json')
    director_cache.atomic_write_json(path, {'key': key, 'checksum': digest(result), 'result': result})
    return path
