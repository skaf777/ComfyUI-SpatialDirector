"""Text-only Stage 2B director over an existing Stage 2A catalog."""
import json
import re
import time
import uuid

from ..packet import split_packet
from . import (autonomous_catalog_normalizer as normalizer, autonomous_director_cache as cache,
               autonomous_director_contract as contract, autonomous_director_diagnostics as diagnostics,
               director_cache, library, vision_client)

SECTION = re.compile(r'\[AUTONOMOUS_DIRECTOR\](.*?)\[/AUTONOMOUS_DIRECTOR\]', re.DOTALL)
REQUEST_CONTRACT_VERSION = '1.1'


class InvalidPlan(ValueError):
    def __init__(self, message, raw):
        super().__init__(message)
        self.raw = raw


def skill_section(text):
    matches = SECTION.findall(text or '')
    if not matches:
        if '[AUTONOMOUS_DIRECTOR]' in str(text or '') or '[/AUTONOMOUS_DIRECTOR]' in str(text or ''):
            raise ValueError('KEYFRAME_SKILL has an incomplete AUTONOMOUS_DIRECTOR section')
        return ''
    if len(matches) != 1 or not matches[0].strip():
        raise ValueError('KEYFRAME_SKILL requires exactly one nonempty AUTONOMOUS_DIRECTOR section')
    return matches[0].strip()


def take_context(text):
    lock, prompt, body = split_packet(text)
    packet = json.loads(body)
    if not isinstance(packet, dict):
        raise ValueError('Take Packet JSON must be an object')
    scene = packet.get('resolved_spatial_scene') or {}
    if not isinstance(scene, dict):
        scene = {}
    fields = ('project_id', 'scene_id', 'shot_id', 'take_id', 'duration_s', 'scene_type',
              'characters', 'objects', 'reference_bindings', 'script', 'scenario', 'events',
              'actions', 'dialogue', 'dialogue_events', 'speech_events', 'constraints', 'audio_references', 'storyboard', 'take_state')
    excluded = {'geometry', 'position', 'size', 'orientation_deg', 'pitch_deg', 'roll_deg',
                'base_y', 'camera', 'camera_json', 'debug_data', 'spatial_facts_json',
                'blocking_map', 'previs', 'renderer', 'editor', 'bbox', 'coordinates',
                'coordinate_system', 'sync', 'frame_check', 'state_reference', 'anchor_source',
                'reference_ref_id', 'ref_id', 'eye_height_m', 'height_m', 'facing',
                'x', 'y', 'z', 'facing_deg', 'yaw', 'roll', 'pitch', 'anchor',
                'blocking_map_revision', 'blocking_map_saved_at', 'delta', 'vertical_anchor'}
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items() if k.lower() not in excluded}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value
    result = {k: clean(packet[k] if k in packet else scene[k]) for k in fields if k in packet or k in scene}
    character_fields = {'char_id', 'name', 'subject_type', 'description', 'appearance', 'role',
                        'posture', 'picture', 'picture_reference', 'reference_bindings', 'action', 'emotion'}
    if isinstance(result.get('characters'), list):
        result['characters'] = [{k: v for k, v in c.items() if k in character_fields}
                                for c in result['characters'] if isinstance(c, dict)]
    if 'objects' not in result:
        bindings = result.get('reference_bindings') or []
        result['objects'] = [{k: b[k] for k in ('object_id', 'name', 'category', 'picture') if k in b}
                             for b in bindings if isinstance(b, dict) and b.get('object_id')]
    result['scene_lock'], result['take_prompt'] = lock, prompt
    return result


def run(*, storyboard_input, manifest, catalog, context_hash, skill, provider, base_url, model,
        api_key, temperature, top_p, top_k, max_tokens, seed, thinking, timeout, max_request_mb,
        chat=None):
    started = time.monotonic()
    take = take_context(storyboard_input)
    expected = {(c.get('code'), c.get('card_id'), c.get('sha256')) for c in library.enabled_cards(manifest)}
    actual = {(c.get('code'), c.get('card_id'), c.get('image_sha256')) for c in catalog.get('cards', [])}
    if not expected or len(expected) != len(catalog.get('cards', [])) or expected != actual:
        raise ValueError('catalog is incomplete or does not match the active gallery')
    gallery = normalizer.normalize_catalog(catalog)
    options = director_cache.normalized_request_options(provider=provider, base_url=base_url, model=model,
        temperature=temperature, top_p=top_p, top_k=top_k, max_tokens=max_tokens, seed=seed,
        thinking=thinking, timeout=timeout, image_analysis_size='Original', image_quality=90,
        max_request_mb=max_request_mb)
    options.pop('api_key_scope', None)
    key = cache.digest({'take': take, 'catalog_hash': catalog['catalog_hash'], 'bindings': take.get('reference_bindings'),
                        'skill_hash': director_cache.sha256_text(skill), 'normalizer': normalizer.VERSION,
                        'options': options, 'contract': contract.SCHEMA,
                        'request_contract_version': REQUEST_CONTRACT_VERSION})
    payload_data = {'TAKE_CONTEXT': take, 'REFERENCE_BINDINGS': take.get('reference_bindings', []),
                    'AVAILABLE_GALLERY': gallery, 'OUTPUT_CONTRACT': {
                        'schema': contract.SCHEMA, 'fps': 24,
                        'required': ['schema', 'take_id', 'duration_s', 'fps', 'status', 'directorial_intent', 'speech_events', 'shots', 'missing_keyframes', 'coverage_warnings', 'continuity_warnings'],
                        'response_root_schema': {'schema': contract.SCHEMA},
                        'response_format': 'Return one JSON object. Its root MUST contain the exact field and value "schema": "spatialdirector.autonomous_director_plan/1". OUTPUT_CONTRACT describes the response and is not the response itself.',
                        'shot_fields': ['shot_id', 'start_s', 'end_s', 'transition_in', 'shot_size', 'composition', 'primary_subject', 'visible_subjects', 'camera', 'action', 'speech_event_ids', 'continuity_start', 'continuity_end', 'keyframes', 'motion_segments', 'tail_action'],
                        'camera_fields': ['angle', 'movement', 'target_id', 'description'],
                        'key_fields': ['key_id', 'card_id or missing_id', 'time_s', 'role', 'priority', 'state', 'selection_reason', 'alternative_cards', 'required_subjects', 'face_required'],
                        'optional_subject_requirements': 'subject_requirements: list of objects with subject_id and explicit visual attributes',
                        'motion_fields': ['from_key', 'to_key', 'subject_motion', 'camera_motion', 'continuity_risks'],
                        'speech_fields': ['event_id', 'speaker_id', 'addressee_id', 'text', 'start_s', 'end_s', 'audio_reference', 'lip_sync', 'gaze_events'],
                        'missing_fields': ['missing_id', 'shot_id', 'time_s', 'priority', 'required_subjects', 'shot_size', 'camera_angle', 'required_action', 'required_gaze', 'required_environment', 'previous_key', 'next_key', 'reason', 'image_generation_prompt'],
                        'key_roles': ['START', 'ACTION', 'END'], 'priorities': ['MANDATORY', 'OPTIONAL'],
                        'transition_in': ['START for first shot', 'CUT for subsequent shots'],
                        'constraints': ['shots cover the take without gaps or overlaps', 'first key is on the first frame of its shot', 'one segment per adjacent key pair within each shot', 'choose existing card codes or reference a missing_id', 'preserve authored speech text and timings', 'unknown speaker, addressee, camera target and audio reference may be null', 'do not invent audio references', 'list each speech event in every shot its interval overlaps'],
                        'statuses': ['READY_FOR_REVIEW', 'MISSING_REQUIRED_IMAGES']}}
    user = json.dumps(payload_data, ensure_ascii=False, separators=(',', ':'))
    chat = chat or vision_client.post_chat
    def send(content):
        payload, _ = vision_client.build_payload(model, [{'role': 'system', 'content': skill}, {'role': 'user', 'content': content}],
            provider=provider, temperature=temperature, top_p=top_p, top_k=top_k, max_tokens=max_tokens, seed=seed, thinking=thinking)
        if vision_client.request_bytes(payload) > vision_client.request_limit_bytes(provider, max_request_mb):
            raise ValueError('director request exceeds MAX REQUEST MB; increase the limit')
        response, notes = chat(options['base_url'], payload, api_key, timeout)
        text, extra = vision_client.completion_text(response)
        truncated = vision_client.completion_finish_reason(response) == 'length'
        return vision_client.redact(text, api_key), notes + extra, response.get('usage'), truncated
    def parse(text):
        cleaned = re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$', '', text.strip(), flags=re.IGNORECASE)
        return contract.validate(json.loads(cleaned), take, catalog)
    with director_cache._key_lock('stage2b:' + key):
        saved = cache.read(key)
        requests, warnings, usage = 0, [], None
        if saved:
            raw = saved['raw']
            try:
                plan, bindings = contract.validate(saved['plan'], take, catalog)
            except (ValueError, TypeError, KeyError) as error:
                path = cache.write('errors', key, {'raw': raw, 'errors': [f'cached plan: {error}']})
                raise InvalidPlan(f'INVALID_PLAN\nCached plan: {error}\nSaved responses: {path}', raw) from error
            warnings = saved.get('warnings', [])
            usage = saved.get('usage')
        else:
            raw, notes, usage, truncated = send(user)
            requests += 1
            cache.write('raw', key, {'response': raw})
            warnings.extend(notes)
            try:
                if truncated:
                    raise ValueError('director response truncated; increase MAX TOKENS')
                plan, bindings = parse(raw)
            except (ValueError, TypeError, KeyError) as first_error:
                try:
                    repaired, notes, repair_usage, truncated = send(user + '\nVALIDATION ERROR: ' + str(first_error) + '\nPREVIOUS RESPONSE:\n' + raw)
                except (ValueError, vision_client.VisionClientError) as error:
                    path = cache.write('errors', key, {'raw': raw, 'errors': [str(first_error), str(error)]})
                    raise InvalidPlan(f'INVALID_PLAN\nOriginal response: {first_error}\nRepair request failed: {error}\nSaved responses: {path}', raw) from error
                requests += 1
                cache.write('raw', key, {'response': raw, 'repair_response': repaired})
                warnings.extend(notes)
                if repair_usage:
                    usage = {'initial': usage, 'repair': repair_usage}
                try:
                    if truncated:
                        raise ValueError('repair response truncated; increase MAX TOKENS')
                    plan, bindings = parse(repaired)
                except (ValueError, TypeError, KeyError) as error:
                    path = cache.write('errors', key, {'raw': raw, 'repair': repaired, 'errors': [str(first_error), str(error)]})
                    raise InvalidPlan(f'INVALID_PLAN\nOriginal response: {first_error}\nRepair response: {error}\nSaved responses: {path}', raw) from error
        try:
            with library._lock(manifest['library_id']):
                current = library.copy_manifest_for_runtime(manifest['library_id'])
                if library.content_signature(current) != library.content_signature(manifest):
                    raise ValueError('gallery changed during directing; rerun')
                active = {library.card_code(c): c for c in library.enabled_cards(current)}
                for binding in bindings:
                    card = active.get(binding['card_id'])
                    if not card or card.get('card_id') != binding['card_uuid'] or card.get('sha256') != binding['image_sha256']:
                        raise ValueError('selected card changed during directing')
                    try:
                        uuid.UUID(str(binding['card_uuid']))
                    except ValueError as error:
                        raise ValueError(f"{binding['card_id']}: invalid card UUID") from error
                    if not re.fullmatch(r'[0-9a-f]{64}', str(binding['image_sha256'] or '')):
                        raise ValueError(f"{binding['card_id']}: invalid image SHA-256")
                    ok, reason = library.verify_card_file(manifest['library_id'], card)
                    if not ok:
                        raise ValueError(reason)
                    binding.update(analysis_context_hash=context_hash, catalog_hash=catalog['catalog_hash'])
                result = {'plan': plan, 'raw': raw, 'bindings': bindings, 'warnings': warnings, 'usage': usage}
                path = cache.write('plans', key, result) if not saved else cache.root() / 'plans' / (key + '.json')
        except (ValueError, OSError, library.LibraryError) as error:
            data = {'raw': raw, 'errors': [str(error)]}
            if not saved and 'repaired' in locals():
                data['repair'] = repaired
            path = cache.write('errors', key, data)
            raise InvalidPlan(f'INVALID_PLAN\nBinding verification: {error}\nSaved responses: {path}', raw) from error
        report = diagnostics.render(plan, catalog, cache_hit=bool(saved), requests=requests,
                                    elapsed=time.monotonic()-started, path=path, warnings=warnings, usage=usage)
        return plan, raw, report, bindings
