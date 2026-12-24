"""Independent visual analysis of active gallery cards."""
import json
import logging
import math
import re
import time
import uuid

from . import autonomous_analysis_cache as cache
from . import autonomous_catalog, director_cache, library, vision_client
from ..packet import split_packet

SCHEMA = 'spatialdirector.autonomous_card_analysis/1'
LOGGER = logging.getLogger('SpatialDirector.AutonomousAnalysis')
SECTION = re.compile(r'\[AUTONOMOUS_ANALYSIS\](.*?)\[/AUTONOMOUS_ANALYSIS\]', re.DOTALL)
STATUSES = {'CONFIRMED', 'PROBABLE', 'AMBIGUOUS', 'UNKNOWN'}
SUBJECT_FIELDS = ('char_id', 'picture', 'identity_status', 'identity_confidence', 'identity_evidence',
                  'screen_position', 'bbox_normalized', 'body_visibility', 'body_orientation',
                  'head_orientation', 'gaze_direction', 'gaze_target', 'posture', 'left_hand',
                  'right_hand', 'emotion', 'facial_expression', 'face_visible', 'mouth_visible',
                  'speech_visibility', 'action', 'action_phase', 'possible_motion_direction', 'occlusions')
CAMERA_FIELDS = ('shot_size', 'vertical_angle', 'horizontal_view', 'roll', 'composition', 'perspective')
ENVIRONMENT_FIELDS = ('reference_pictures', 'location', 'visible_landmarks', 'lighting', 'foreground', 'background', 'visible_objects')
CONTINUITY_FIELDS = ('costume', 'props', 'contact_points', 'screen_order', 'visual_anchors')


def skill_section(text):
    matches = SECTION.findall(text or '')
    if len(matches) != 1 or not matches[0].strip():
        raise ValueError('KEYFRAME_SKILL is missing one nonempty [AUTONOMOUS_ANALYSIS] ... [/AUTONOMOUS_ANALYSIS] section')
    return matches[0].strip()


def reference_context(storyboard_input, take):
    _, _, body = split_packet(storyboard_input)
    packet = json.loads(body)
    scene = packet.get('resolved_spatial_scene') or {}
    scene = scene if isinstance(scene, dict) else {}
    raw = packet.get('characters', scene.get('characters', []))
    characters = []
    for character in raw if isinstance(raw, list) else []:
        if isinstance(character, dict):
            characters.append({key: character[key] for key in
                ('char_id', 'name', 'picture', 'picture_reference', 'reference_bindings') if key in character})
    return {'characters': characters, 'reference_bindings': take.get('reference_bindings') or []}


def normalize_bindings(value, *, top=True):
    if isinstance(value, dict):
        return {key: normalize_bindings(item, top=False) for key, item in sorted(value.items())}
    if isinstance(value, list):
        items = [normalize_bindings(item, top=False) for item in value]
        return sorted(items, key=director_cache.canonical_bytes) if top else items
    return value


def validate(document, characters):
    if not isinstance(document, dict) or document.get('schema') != SCHEMA:
        raise ValueError(f'analysis schema must be {SCHEMA}')
    for key, typ in [('description', str), ('subjects', list), ('camera', dict),
                     ('environment', dict), ('relationships', list), ('continuity', dict),
                     ('uncertainties', list), ('quality_warnings', list)]:
        if not isinstance(document.get(key), typ):
            raise ValueError(f'analysis {key} must be {typ.__name__}')
    for key, fields in [('camera', CAMERA_FIELDS), ('environment', ENVIRONMENT_FIELDS), ('continuity', CONTINUITY_FIELDS)]:
        missing = [field for field in fields if field not in document[key]]
        if missing:
            raise ValueError(f'analysis {key} is missing: {", ".join(missing)}')
    for field in ('reference_pictures', 'visible_landmarks', 'foreground', 'background', 'visible_objects'):
        if not isinstance(document['environment'][field], list):
            raise ValueError(f'environment {field} must be a list')
    for field in CONTINUITY_FIELDS:
        if not isinstance(document['continuity'][field], list):
            raise ValueError(f'continuity {field} must be a list')
    if len(document['subjects']) > 1:
        for field in ('costume', 'props', 'contact_points'):
            for item in document['continuity'][field]:
                if not isinstance(item, dict) or not (item.get('char_id') or item.get('participant_ids')):
                    raise ValueError(f'continuity {field} entries must identify participants when multiple subjects are present')
        for item in document['relationships']:
            if not isinstance(item, dict) or not item.get('participant_ids'):
                raise ValueError('relationships must identify participant_ids when multiple subjects are present')
    ids = {str(c['char_id']) for c in characters if c.get('char_id')}
    for subject in document['subjects']:
        if not isinstance(subject, dict) or subject.get('identity_status') not in STATUSES:
            raise ValueError('subject identity_status is invalid')
        missing = [field for field in SUBJECT_FIELDS if field not in subject]
        if missing:
            raise ValueError(f'subject is missing: {", ".join(missing)}')
        if not isinstance(subject['identity_evidence'], list) or not isinstance(subject['occlusions'], list):
            raise ValueError('subject identity_evidence and occlusions must be lists')
        for field in ('face_visible', 'mouth_visible'):
            if subject[field] is not None and not isinstance(subject[field], bool):
                raise ValueError(f'subject {field} must be boolean or null')
        char_id = subject.get('char_id')
        if char_id is not None and (not isinstance(char_id, str) or char_id not in ids):
            raise ValueError('subject char_id is not in the character registry')
        if subject['identity_status'] == 'UNKNOWN' and char_id is not None:
            raise ValueError('UNKNOWN identity must not have a char_id')
        confidence = subject.get('identity_confidence')
        if confidence is not None and (isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0 <= confidence <= 1):
            raise ValueError('identity_confidence must be null or between 0 and 1')
        box = subject.get('bbox_normalized')
        if box is not None and (not isinstance(box, list) or len(box) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in box) or box[0] > box[2] or box[1] > box[3]):
            raise ValueError('bbox_normalized must be ordered coordinates between 0 and 1')
    return {k: v for k, v in document.items() if k not in ('card_id', 'code', 'image_sha256')}


def analyze(*, manifest, take, images, system_prompt, keyframe_skill, provider, base_url, model,
            api_key, temperature, top_p, top_k, max_tokens, seed, thinking, timeout,
            image_analysis_size, image_quality, max_request_mb, progress=None, interrupted=None, chat=None):
    started = time.monotonic()
    section = skill_section(keyframe_skill)
    if not system_prompt.strip():
        raise ValueError('SYSTEM_PROMPT is empty')
    if provider not in vision_client.PROVIDERS or not str(model).strip():
        raise ValueError('Select a supported PROVIDER and MODEL with image input')
    if image_analysis_size not in vision_client.SIZE_MODES:
        raise ValueError('Invalid IMAGE ANALYSIS SIZE')
    if not manifest.get('present') or not manifest.get('enabled'):
        raise ValueError('The selected gallery is missing or disabled')
    cards = library.enabled_cards(manifest)
    if not cards:
        raise ValueError('The selected gallery has no active cards')
    name = library.resolve_library_name(manifest['library_id'])
    characters = sorted(take.get('characters') or [], key=lambda c: (str(c.get('char_id') or ''), str(c.get('name') or '')))
    bindings = normalize_bindings(take.get('reference_bindings') or [])
    references = []
    for index, image in enumerate(images, 1):
        if image is not None:
            url = vision_client.tensor_data_url(image, image_analysis_size, image_quality)
            references.append({'picture': index, 'sha256': cache.digest(director_cache.strict_tensor_signature(image)), 'url': url})
    reference_data = [{k: r[k] for k in ('picture', 'sha256')} for r in references]
    options = director_cache.normalized_request_options(provider=provider, base_url=base_url, model=model,
        temperature=temperature, top_p=top_p, top_k=top_k, max_tokens=max_tokens, seed=seed,
        thinking=thinking, timeout=timeout, image_analysis_size=image_analysis_size,
        image_quality=image_quality, max_request_mb=max_request_mb)
    options.pop('api_key_scope', None)
    context = {'references': reference_data, 'bindings': bindings, 'characters': characters,
               'system_prompt_hash': director_cache.sha256_text(system_prompt),
               'skill_hash': director_cache.sha256_text(section), 'options': options, 'schema': SCHEMA}
    context_hash = cache.digest(context)
    lines = ['AUTONOMOUS — STAGE 2A', f'Library: {name}', f'Active cards: {len(cards)}', f'References: {len(references)}']
    result, failures, hits, analyzed, requests = [], [], 0, 0, 0
    native_chat = chat is None
    chat = chat or vision_client.post_chat

    def count_request():
        nonlocal requests
        requests += 1
    limit = vision_client.request_limit_bytes(provider, max_request_mb)
    for index, card in enumerate(cards, 1):
        if interrupted:
            interrupted()
        code = str(card.get('code') or '?')
        key = cache.digest({'context': context, 'image_sha256': card.get('sha256')})
        with cache.lock(key):
            try:
                ok, reason = library.verify_card_file(name, card)
                if not ok or not re.fullmatch(r'[0-9a-f]{64}', str(card.get('sha256') or '')):
                    raise ValueError(reason or 'missing or invalid image SHA-256')
                try:
                    uuid.UUID(str(card.get('card_id') or ''))
                except ValueError as error:
                    raise ValueError('invalid card UUID') from error
                analysis, reason = cache.read(key)
                if analysis is not None:
                    try:
                        analysis = validate(analysis, characters)
                    except ValueError:
                        analysis, reason = None, 'invalid cached analysis'
                if analysis is not None:
                    hits += 1
                else:
                    lines.append(f'Cache MISS {code}: {reason}')
                    LOGGER.info('Analyzing %s [%d/%d]', code, index, len(cards))
                    content = [{'type': 'text', 'text': json.dumps({'characters': characters, 'reference_bindings': bindings}, ensure_ascii=False, sort_keys=True)}]
                    for ref in references:
                        content.extend([{'type': 'text', 'text': f"<Picture {ref['picture']}>"},
                                        {'type': 'image_url', 'image_url': {'url': ref['url']}}])
                    content.extend([{'type': 'text', 'text': '<Gallery image>'},
                                    {'type': 'image_url', 'image_url': {'url': vision_client.file_data_url(library.image_path(name, card), image_analysis_size, image_quality)}}])
                    payload, _ = vision_client.build_payload(model, [{'role': 'system', 'content': system_prompt.strip() + '\n\n' + section}, {'role': 'user', 'content': content}], provider=provider, temperature=temperature, top_p=top_p, top_k=top_k, max_tokens=max_tokens, seed=seed, thinking=thinking)
                    if vision_client.request_bytes(payload) > limit:
                        raise ValueError('request exceeds MAX REQUEST MB; lower IMAGE ANALYSIS SIZE or raise the limit')
                    if native_chat:
                        response, notes = chat(options['base_url'], payload, api_key, timeout, on_request=count_request)
                    else:
                        count_request()
                        response, notes = chat(options['base_url'], payload, api_key, timeout)
                        requests += sum('retried without' in note for note in notes)
                    text, _ = vision_client.completion_text(response)
                    if vision_client.completion_finish_reason(response) == 'length':
                        raise ValueError('model response was truncated')
                    text = re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$', '', text.strip(), flags=re.IGNORECASE)
                    analysis = validate(json.loads(text), characters)
                    if interrupted:
                        interrupted()
                    with library._lock(name):
                        current = library.load_manifest(name)
                        current_card = library.find_card(current, card.get('card_id'))
                        if not current_card or current_card.get('sha256') != card.get('sha256') or not current_card.get('enabled', True):
                            raise ValueError('card was removed or changed during analysis')
                        ok, reason = library.verify_card_file(name, current_card)
                        if not ok:
                            raise ValueError(reason)
                        cache.write(key, analysis)
                    analyzed += 1
                result.append({**analysis, 'card_id': card['card_id'], 'code': code, 'image_sha256': card['sha256']})
            except (ValueError, OSError, vision_client.VisionClientError, library.LibraryError) as error:
                hint = 'visual request failed; check model image-input support: ' if isinstance(error, vision_client.VisionClientError) else ''
                failures.append(f'{code}: {hint}{vision_client.redact(str(error), api_key)}')
        if progress:
            progress(index, len(cards))
    current = library.copy_manifest_for_runtime(name)
    if library.content_signature(current) != library.content_signature(manifest):
        failures.append('gallery changed during catalog analysis')
    else:
        for card in library.enabled_cards(current):
            ok, reason = library.verify_card_file(name, card)
            if not ok:
                failures.append(f"{card.get('code')}: {reason}")
    counts = {status: sum(s.get('identity_status') == status for card in result for s in card['subjects']) for status in STATUSES}
    stats = {'active': len(cards), 'cache_hits': hits, 'analyzed': analyzed, 'failed': len(failures), 'ambiguous': counts['AMBIGUOUS']}
    lines.extend([f'Cache HIT: {hits}', f'Cache MISS: {len(cards)-hits}', f'API requests: {requests}', f'Analysis time: {time.monotonic()-started:.1f} s'])
    lines.extend(f'{status.title()} identities: {counts[status]}' for status in ('CONFIRMED', 'PROBABLE', 'AMBIGUOUS', 'UNKNOWN'))
    lines.append(f'Failed cards: {len(failures)}')
    lines.extend(failures)
    if not failures:
        _, path = autonomous_catalog.save(name, context_hash, reference_data, result, stats)
        lines.extend([f'Analysis context: {context_hash}', f'Catalog: {path}', 'CATALOG READY'])
    else:
        director_cache.atomic_write_json(cache.root() / 'errors' / (cache.digest([name, context_hash]) + '.json'),
                                         {'library_id': name, 'context_hash': context_hash, 'errors': failures})
        lines.append('CATALOG INCOMPLETE')
    report = '\n'.join(lines)
    LOGGER.info('\n%s', report)
    return report
