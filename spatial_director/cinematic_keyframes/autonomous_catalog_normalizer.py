"""Read-only, compact representation of Stage 2A visual evidence."""
import copy
import re

from .autonomous_analysis import picture_number, SUBJECT_FIELDS, CAMERA_FIELDS, ENVIRONMENT_FIELDS, CONTINUITY_FIELDS

VERSION = '1'
SIZES = {'EXTREME_WIDE', 'WIDE', 'FULL', 'MEDIUM_WIDE', 'MEDIUM',
         'MEDIUM_CLOSE_UP', 'CLOSE_UP', 'EXTREME_CLOSE_UP', 'UNKNOWN'}


def shot_size(value):
    text = re.sub(r'[^A-Z0-9]+', '_', str(value or '').upper()).strip('_')
    text = {'MEDIUM_CLOSE': 'MEDIUM_CLOSE_UP', 'CLOSE': 'CLOSE_UP',
            'EXTREME_CLOSE': 'EXTREME_CLOSE_UP'}.get(text, text)
    return text if text in SIZES else 'UNKNOWN'


def normalize_catalog(catalog):
    cards = []
    for source in catalog.get('cards', []):
        card = {k: copy.deepcopy(source[k]) for k in ('code', 'description', 'relationships', 'uncertainties', 'quality_warnings') if k in source}
        card['subjects'] = [{k: copy.deepcopy(s[k]) for k in (*SUBJECT_FIELDS, 'field_certainty', 'identity_source') if k in s}
                            for s in source.get('subjects', []) if isinstance(s, dict)]
        for field, allowed in (('camera', CAMERA_FIELDS), ('environment', ENVIRONMENT_FIELDS), ('continuity', CONTINUITY_FIELDS)):
            value = source.get(field)
            card[field] = {k: copy.deepcopy(value[k]) for k in allowed if k in value} if isinstance(value, dict) else {}
        for subject in card.get('subjects', []):
            if isinstance(subject, dict):
                subject['picture'] = picture_number(subject.get('picture'))
        camera = card.get('camera')
        if isinstance(camera, dict):
            camera['shot_size'] = shot_size(camera.get('shot_size'))
        continuity = card.get('continuity')
        if isinstance(continuity, dict):
            raw_order = continuity.get('screen_order', [])
            subjects = [s for s in card.get('subjects', []) if isinstance(s, dict)]
            identified = [s for s in subjects if s.get('char_id') and s.get('identity_status') in ('CONFIRMED', 'PROBABLE')]
            if identified and all(isinstance(s.get('bbox_normalized'), list) and len(s['bbox_normalized']) == 4 for s in identified):
                ordered = sorted(identified, key=lambda s: s['bbox_normalized'][0])
                if all(a['bbox_normalized'][2] <= b['bbox_normalized'][0] for a, b in zip(ordered, ordered[1:])):
                    continuity['identified_screen_order'] = [s['char_id'] for s in ordered]
            if 'identified_screen_order' not in continuity and isinstance(raw_order, list):
                ordered, unidentified = [], []
                for entry in raw_order:
                    if not isinstance(entry, str):
                        unidentified.append(entry)
                        continue
                    matches = [s['char_id'] for s in identified if re.search(
                        r'(?<!\w)' + re.escape(str(s['char_id'])) + r'(?!\w)', entry, re.IGNORECASE)]
                    if len(set(matches)) == 1 and matches[0] not in ordered:
                        ordered.append(matches[0])
                    else:
                        unidentified.append(entry)
                if ordered:
                    continuity['identified_screen_order'] = ordered
                if unidentified:
                    continuity['unidentified_screen_order'] = unidentified
            continuity['unidentified_participants'] = [s for s in subjects if not s.get('char_id')]
            continuity['source_screen_order'] = raw_order
        cards.append(card)
    return cards
