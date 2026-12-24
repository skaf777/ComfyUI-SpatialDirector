"""Catalog assembly and loading for subsequent autonomous stages."""
import json
from . import autonomous_analysis_cache as cache
from . import director_cache

SCHEMA = 'spatialdirector.autonomous_catalog/1'


def path_for(library_id, context_hash):
    return cache.root() / 'catalogs' / cache.digest(str(library_id)) / (context_hash + '.json')


def save(library_id, context_hash, references, cards, statistics):
    content = {'schema': SCHEMA, 'library_id': library_id, 'references': references, 'cards': cards}
    catalog = {**content, 'catalog_hash': cache.digest(content), 'statistics': statistics}
    path = path_for(library_id, context_hash)
    director_cache.atomic_write_json(path, catalog)
    return catalog, path


def load(library_id, context_hash):
    catalog = json.loads(path_for(library_id, context_hash).read_text(encoding='utf-8'))
    content = {key: catalog[key] for key in ('schema', 'library_id', 'references', 'cards')}
    if content['schema'] != SCHEMA or content['library_id'] != library_id or cache.digest(content) != catalog.get('catalog_hash'):
        raise ValueError('catalog integrity mismatch')
    return catalog
