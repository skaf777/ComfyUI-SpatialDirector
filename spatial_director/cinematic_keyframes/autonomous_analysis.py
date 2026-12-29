"""Independent visual analysis of active gallery cards."""
import json
import copy
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from threading import Event, Lock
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


def picture_number(value):
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    match = re.fullmatch(r'\s*(?:<Picture\s+)?(\d+)>?\s*', str(value or ''), re.IGNORECASE)
    return int(match.group(1)) if match and int(match.group(1)) > 0 else None


def identity_map(characters, bindings):
    mapping = {}
    def entries(value):
        if isinstance(value, dict):
            yield value
            for child in value.values():
                if isinstance(child, (dict, list)):
                    yield from entries(child)
        elif isinstance(value, list):
            for child in value:
                yield from entries(child)

    for entry in [*characters, *entries(bindings)]:
        if not isinstance(entry, dict) or not entry.get('char_id'):
            continue
        picture = picture_number(entry.get('picture') or entry.get('picture_reference'))
        if picture:
            mapping.setdefault(str(entry['char_id']), set()).add(picture)
    return mapping


def normalize_response(document, characters):
    result = copy.deepcopy(document)
    if not isinstance(result, dict):
        return result
    subjects = result.get('subjects')
    for subject in subjects if isinstance(subjects, list) else []:
        if not isinstance(subject, dict):
            continue
        for field in ('char_id', 'picture'):
            if isinstance(subject.get(field), str) and subject[field].strip().upper() == 'UNKNOWN':
                subject[field] = None
    aliases = {}
    for c in characters:
        for value in (c.get('char_id'), c.get('name')):
            if value and c.get('char_id'):
                aliases.setdefault(str(value).strip().casefold(), set()).add(c['char_id'])
    continuity = result.get('continuity')
    if not isinstance(continuity, dict):
        return result
    for group in ('costume', 'props', 'contact_points'):
        items = continuity.get(group)
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict) or item.get('char_id') or item.get('participant_ids'):
                continue
            for key in ('character', 'character_id', 'owner', 'owner_id'):
                raw = item.get(key)
                matches = aliases.get(str(raw or '').strip().casefold(), set())
                if len(matches) == 1:
                    item['char_id'] = next(iter(matches))
                    break
    return result


def validate(document, characters, bindings=()):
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
    group_shot = len(document['subjects']) > 1
    has_unnamed = any(isinstance(s, dict) and s.get('identity_status') in ('UNKNOWN', 'AMBIGUOUS')
                      and s.get('char_id') is None for s in document['subjects'])
    ids = {str(c['char_id']) for c in characters if c.get('char_id')}
    pictures = identity_map(characters, bindings)
    groups = {'relationships': document['relationships'],
              **{k: document['continuity'][k] for k in ('costume', 'props', 'contact_points')}}
    for field, entries in groups.items():
        for item in entries:
            if not isinstance(item, dict):
                if group_shot:
                    raise ValueError(f'{field} entries must describe their participants')
                continue
            char_id = item.get('char_id')
            if char_id is not None and (not isinstance(char_id, str) or char_id not in ids):
                raise ValueError('participant char_id is not in the character registry')
            participants = item.get('participant_ids')
            # A cropped or unidentified person can be described by position without a cast ID.
            unassigned = (has_unnamed and char_id is None and isinstance(item.get('description'), str)
                          and bool(item['description'].strip()) and (participants == [] or
                          (field != 'relationships' and 'char_id' in item and participants is None)))
            if participants is not None and (not isinstance(participants, list) or
                    (not participants and not unassigned) or
                    any(not isinstance(p, str) or p not in ids for p in participants)):
                raise ValueError('participant_ids must contain known character IDs')
            if group_shot and not (participants or (field != 'relationships' and char_id) or unassigned):
                raise ValueError(f'{field} entries must identify participants or describe an unidentified subject')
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
        if subject['identity_status'] in ('UNKNOWN', 'AMBIGUOUS') and (char_id is not None or subject.get('picture') is not None):
            raise ValueError('UNKNOWN or AMBIGUOUS identity must not have a char_id or picture')
        picture = subject.get('picture')
        if picture is not None:
            number = picture_number(picture)
            if not number or (char_id and char_id in pictures and number not in pictures[char_id]):
                raise ValueError('subject Picture does not match character reference bindings')
            if char_id and len(pictures.get(char_id, ())) > 1:
                raise ValueError('character has conflicting Picture reference bindings')
        confidence = subject.get('identity_confidence')
        if confidence is not None and (isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0 <= confidence <= 1):
            raise ValueError('identity_confidence must be null or between 0 and 1')
        box = subject.get('bbox_normalized')
        if box is not None and (not isinstance(box, list) or len(box) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in box) or box[0] > box[2] or box[1] > box[3]):
            raise ValueError('bbox_normalized must be ordered coordinates between 0 and 1')
    return {k: v for k, v in document.items() if k not in ('card_id', 'code', 'image_sha256')}


def parse_response(text, characters, bindings):
    cleaned = re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$', '', text.strip(), flags=re.IGNORECASE)
    document = json.loads(cleaned)
    normalized = normalize_response(document, characters)
    return validate(normalized, characters, bindings), normalized != document or cleaned != text.strip()


def analyze(**kwargs):
    name = str(kwargs.get('manifest', {}).get('library_id') or '')
    with library._lock(name):
        if name in cache.ACTIVE_LIBRARIES:
            raise ValueError('Photo analysis is already running for this gallery.')
        cache.ACTIVE_LIBRARIES.add(name)
    try:
        return _analyze(**kwargs)
    finally:
        with library._lock(name):
            cache.ACTIVE_LIBRARIES.discard(name)


def _analyze(*, manifest, take, images, system_prompt, keyframe_skill, provider, base_url, model,
            api_key, temperature, top_p, top_k, max_tokens, seed, thinking, timeout,
            image_analysis_size, image_quality, max_request_mb, progress=None, interrupted=None, chat=None, node_id=None,
            return_catalog=False):
    started = time.monotonic()
    section = skill_section(keyframe_skill)
    if not system_prompt.strip():
        raise ValueError('SYSTEM_PROMPT is empty')
    if provider not in vision_client.PROVIDERS or not str(model).strip():
        raise ValueError('Select a supported PROVIDER and MODEL with image input')
    if provider != 'DeepSeek' and thinking in vision_client.DEEPSEEK_EFFORTS:
        raise ValueError('LOW, HIGH and MAX require DeepSeek. For a local server choose OFF, ON or AUTO.')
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
    context = cache.photo_context(name, context)
    context_hash = cache.digest(context)
    scope = cache.review_scope(context)
    # Effort changes how we request missing descriptions. Never resend a completed
    # photo if the model, images, scene, instructions and all other settings match.
    modes = ('OFF', *vision_client.DEEPSEEK_EFFORTS, 'ON', 'AUTO') if provider == 'DeepSeek' else (
        ('ON', 'AUTO') if options['thinking'] == 'OFF' else ())
    reuse_contexts = [{**context, 'options': {**context['options'], 'thinking': mode}}
                      for mode in modes if mode != options['thinking']]
    lines = ['AUTONOMOUS — STAGE 2A', f'Library: {name}', f'Active cards: {len(cards)}', f'References: {len(references)}']
    workers = min(4, len(cards)) if provider == 'DeepSeek' else 1
    lines.append(f'Concurrent card limit: {workers}')
    results = [None] * len(cards)
    errors = [None] * len(cards)
    misses = [None] * len(cards)
    metrics = [Counter() for _ in cards]
    state_lock = Lock()
    stopping = Event()
    rate_limited = Event()
    native_chat = chat is None
    chat = chat or vision_client.post_chat
    limit = vision_client.request_limit_bytes(provider, max_request_mb)
    previous = cache.read_state(name)
    same_scope = previous and (previous.get('context_hash') == context_hash or previous.get('review_scope') == scope)
    previous_cards = previous.get('cards', {}) if same_scope else {}
    state = {'library_id': name, 'context_hash': context_hash, 'node_id': node_id, 'phase': 'START', 'characters': characters,
             'bindings': bindings, 'review_scope': scope, 'cards': {}}
    for card in cards:
        key = (cache.review_key(card, scope) or cache.review_key(card, context_hash)
               or cache.digest({'context': context, 'image_sha256': card.get('sha256')}))
        old = previous_cards.get(card['card_id'], {})
        state['cards'][card['card_id']] = {'code': card['code'], 'image_sha256': card['sha256'],
            'key': key, 'status': old.get('status', 'PENDING') if old.get('key') == key else 'PENDING',
            'reason': old.get('reason', '') if old.get('key') == key else '',
            'attempts': old.get('attempts', 0) if old.get('key') == key else 0}
    cache.write_state(state)

    def set_status(card, status, reason='', attempts=0, cached_key=None):
        with state_lock:
            state['phase'] = 'UPDATE'
            entry = state['cards'][card['card_id']]
            entry.update(status=status, reason=reason, attempts=attempts)
            if cached_key is not None:
                entry['key'] = cached_key
            cache.write_state(state)

    def send(content, counts):
        def count_request():
            counts['requests'] += 1
        payload, _ = vision_client.build_payload(model, [
            {'role': 'system', 'content': system_prompt.strip() + '\n\n' + section},
            {'role': 'user', 'content': content}], provider=provider, temperature=temperature,
            top_p=top_p, top_k=top_k, max_tokens=max_tokens, thinking=thinking)
        if vision_client.request_bytes(payload) > limit:
            raise ValueError('request exceeds MAX REQUEST MB; lower IMAGE ANALYSIS SIZE or raise the limit')
        if native_chat:
            response, notes = chat(options['base_url'], payload, api_key, timeout, on_request=count_request)
        else:
            count_request()
            response, notes = chat(options['base_url'], payload, api_key, timeout)
            counts['requests'] += sum('retried without' in note for note in notes)
        text, _ = vision_client.completion_text(response)
        return vision_client.redact(text, api_key), vision_client.completion_finish_reason(response) == 'length'

    def process_card(index, card):
        counts = metrics[index]
        if workers == 1 and interrupted:
            interrupted()
        code = str(card.get('code') or '?')
        key = state['cards'][card['card_id']]['key']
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
                cached_key = key
                review_key = cache.review_key(card, scope) or cache.review_key(card, context_hash)
                if not review_key and analysis is None and reason == 'new image or changed analysis context':
                    for prior in reuse_contexts:
                        prior_key = cache.digest({'context': prior, 'image_sha256': card['sha256']})
                        prior_analysis, _ = cache.read(prior_key)
                        if prior_analysis is None:
                            continue
                        try:
                            analysis = validate(prior_analysis, characters, bindings)
                        except ValueError:
                            continue
                        cached_key = prior_key
                        break
                if analysis is not None:
                    counts['hits'] += 1
                    try:
                        analysis = validate(analysis, characters, bindings)
                    except ValueError as error:
                        counts['reviews'] += 1
                        errors[index] = f'{code}: review required: {error}'
                        set_status(card, 'REVIEW', str(error))
                        return
                    set_status(card, 'ANALYZED', cached_key=cached_key)
                elif reason != 'new image or changed analysis context':
                    counts['reviews'] += 1
                    errors[index] = f'{code}: review required: {reason}'
                    set_status(card, 'REVIEW', reason)
                    return
                else:
                    misses[index] = f'Cache MISS {code}: {reason}'
                    saved = cache.read_raw(key)
                    if saved and (saved.get('context_hash') != context_hash or saved.get('image_sha256') != card['sha256']):
                        saved = None
                    attempts = int(saved.get('attempts', 0)) if saved else 0
                    text = saved.get('response', '') if saved else ''
                    truncated = bool(saved and saved.get('reason') == 'model response was truncated')
                    if not text:
                        if stopping.is_set() or rate_limited.is_set():
                            return
                        set_status(card, 'ANALYZING')
                        LOGGER.info('Analyzing %s [%d/%d]', code, index + 1, len(cards))
                        content = [{'type': 'text', 'text': json.dumps({'characters': characters, 'reference_bindings': bindings}, ensure_ascii=False, sort_keys=True)}]
                        for ref in references:
                            content.extend([{'type': 'text', 'text': f"<Picture {ref['picture']}>"},
                                            {'type': 'image_url', 'image_url': {'url': ref['url']}}])
                        content.extend([{'type': 'text', 'text': '<Gallery image>'},
                                        {'type': 'image_url', 'image_url': {'url': vision_client.file_data_url(library.image_path(name, card), image_analysis_size, image_quality)}}])
                        counts['visual_requests'] += 1
                        prior_entry = previous_cards.get(card['card_id'], {})
                        if prior_entry.get('image_sha256') == card['sha256'] and prior_entry.get('status') in ('FAILED', 'REVIEW'):
                            counts['visual_retries'] += 1
                        text, truncated = send(content, counts)
                    while True:
                        try:
                            if truncated:
                                raise ValueError('model response was truncated')
                            analysis, repaired = parse_response(text, characters, bindings)
                            if repaired:
                                counts['local_repairs'] += 1
                            break
                        except (ValueError, TypeError) as error:
                            original = saved.get('original_response') if saved else None
                            if (isinstance(original, str) and original and original != text
                                    and not saved.get('original_truncated')
                                    and ('original_checksum' not in saved or cache.digest(original) == saved['original_checksum'])):
                                try:
                                    analysis, _ = parse_response(original, characters, bindings)
                                except (ValueError, TypeError):
                                    pass
                                else:
                                    counts['local_repairs'] += 1
                                    break
                            reason = vision_client.redact(str(error), api_key)
                            cache.write_raw(key, context_hash, card, text, reason, attempts)
                            if attempts >= 2:
                                raise ValueError(reason) from error
                            set_status(card, 'REPAIRING', reason, attempts)
                            if stopping.is_set() or rate_limited.is_set():
                                return
                            if workers == 1 and interrupted:
                                interrupted()
                            attempts += 1
                            # Persist before the request so interruptions cannot reset the limit.
                            cache.write_raw(key, context_hash, card, text, reason, attempts)
                            counts['text_repairs'] += 1
                            text, truncated = send([{'type': 'text', 'text': 'Correct the complete JSON to satisfy the validation error. Return the complete JSON.\nValidation error: ' + reason + '\nPrevious response:\n' + text}], counts)
                    if workers == 1 and interrupted:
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
                    counts['analyzed'] += 1
                    set_status(card, 'ANALYZED', attempts=attempts)
                results[index] = {**analysis, 'card_id': card['card_id'], 'code': code, 'image_sha256': card['sha256']}
                if review_key:
                    results[index]['review_key'] = review_key
            except (ValueError, OSError, vision_client.VisionClientError, library.LibraryError) as error:
                hint = 'visual request failed; check model image-input support: ' if isinstance(error, vision_client.VisionClientError) else ''
                reason = hint + vision_client.redact(str(error), api_key)
                if isinstance(error, vision_client.VisionClientError) and error.status == 429:
                    rate_limited.set()
                errors[index] = f'{code}: {reason}'
                saved = cache.read_raw(key)
                set_status(card, 'FAILED', reason, int(saved.get('attempts', 0)) if saved else 0)

    if workers == 1:
        for index, card in enumerate(cards):
            process_card(index, card)
            if progress:
                progress(index + 1, len(cards))
            if rate_limited.is_set():
                break
    else:
        completed = 0
        remaining = iter(enumerate(cards))
        pending = set()
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='sd-card') as pool:
            try:
                while True:
                    if interrupted:
                        interrupted()
                    while len(pending) < workers and not rate_limited.is_set():
                        item = next(remaining, None)
                        if item is None:
                            break
                        pending.add(pool.submit(process_card, *item))
                    if not pending:
                        break
                    done, pending = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
                    for future in done:
                        future.result()
                        completed += 1
                        if progress:
                            progress(completed, len(cards))
            finally:
                stopping.set()
                for future in pending:
                    future.cancel()

    result = [record for record in results if record is not None]
    failures = [error for error in errors if error]
    lines.extend(message for message in misses if message)
    if rate_limited.is_set():
        lines.append('Provider rate limit reached. Run again later to resume unfinished cards.')
    totals = sum(metrics, Counter())
    current = library.copy_manifest_for_runtime(name)
    if library.content_signature(current) != library.content_signature(manifest):
        failures.append('gallery changed during catalog analysis')
    else:
        for card in library.enabled_cards(current):
            ok, reason = library.verify_card_file(name, card)
            if not ok:
                failures.append(f"{card.get('code')}: {reason}")
    counts = {status: sum(s.get('identity_status') == status for card in result for s in card['subjects']) for status in STATUSES}
    stats = {'active': len(cards), 'cache_hits': totals['hits'], 'analyzed': totals['analyzed'], 'failed': len(failures), 'ambiguous': counts['AMBIGUOUS']}
    hits = totals['hits']
    miss_count = sum(message is not None for message in misses)
    lines.extend([f'Cache HIT: {hits}', f'Cache MISS: {miss_count}', f'Pending recovery: {miss_count}',
                  f"Local repairs: {totals['local_repairs']}", f"Text-only repairs: {totals['text_repairs']}",
                  f"Visual requests: {totals['visual_requests']}", f"Visual retries: {totals['visual_retries']}",
                  f"API requests: {totals['requests']}", 'Previously cached images resent: 0',
                  f'Successfully analyzed: {len(result)}', f"Review required: {totals['reviews']}",
                  f'Analysis time: {time.monotonic()-started:.1f} s'])
    lines.extend(f'{status.title()} identities: {counts[status]}' for status in ('CONFIRMED', 'PROBABLE', 'AMBIGUOUS', 'UNKNOWN'))
    lines.append(f'Failed cards: {len(failures)}')
    lines.extend(failures)
    catalog = None
    if not failures:
        catalog, path = autonomous_catalog.save(name, context_hash, reference_data, result, stats)
        lines.extend([f'Analysis context: {context_hash}', f'Catalog: {path}', 'CATALOG READY'])
    else:
        director_cache.atomic_write_json(cache.root() / 'errors' / (cache.digest([name, context_hash]) + '.json'),
                                         {'library_id': name, 'context_hash': context_hash, 'errors': failures})
        lines.append('CATALOG INCOMPLETE')
    report = '\n'.join(lines)
    LOGGER.info('\n%s', report)
    return (report, catalog, context_hash) if return_catalog else report
