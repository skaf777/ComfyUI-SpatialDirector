"""Structural validation for autonomous director plans."""
import copy
import math
import re

from .autonomous import _frame
from .autonomous_analysis import identity_map, picture_number

SCHEMA = 'spatialdirector.autonomous_director_plan/1'
STATUSES = {'READY_FOR_REVIEW', 'MISSING_REQUIRED_IMAGES', 'INVALID_PLAN'}


def validate(plan, take, catalog):
    if not isinstance(plan, dict):
        raise ValueError(f'plan must be a JSON object; received {type(plan).__name__}')
    if 'schema' not in plan:
        raise ValueError(f'plan root field "schema" is missing; expected {SCHEMA!r}')
    if plan['schema'] != SCHEMA:
        value = repr(plan['schema'])
        raise ValueError(f'plan root field "schema" must be {SCHEMA!r}; received {value[:160]}')
    if plan.get('fps') != 24 or isinstance(plan.get('fps'), bool):
        raise ValueError('fps must be 24')
    def number(value, field):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'{field} must be a finite number')
        return value
    duration = number(plan.get('duration_s'), 'duration_s')
    if duration <= 0 or abs(duration - number(take.get('duration_s'), 'take duration_s')) > 1e-8:
        raise ValueError('duration does not match Take Packet')
    if plan.get('take_id') != take.get('take_id'):
        raise ValueError('take_id does not match Take Packet')
    if plan.get('status') not in STATUSES - {'INVALID_PLAN'}:
        raise ValueError('invalid plan status')
    for field in ('directorial_intent',):
        if not isinstance(plan.get(field), str):
            raise ValueError(f'{field} must be text')
    for field in ('coverage_warnings', 'continuity_warnings'):
        if not isinstance(plan.get(field), list):
            raise ValueError(f'{field} must be a list')
    entries = catalog.get('cards', [])
    cards = {c['code']: c for c in entries}
    if len(cards) != len(entries):
        raise ValueError('catalog contains duplicate card codes')
    missing = plan.get('missing_keyframes')
    events = plan.get('speech_events')
    shots = plan.get('shots')
    if not isinstance(missing, list) or not isinstance(events, list) or not isinstance(shots, list) or not shots:
        raise ValueError('missing_keyframes, speech_events and nonempty shots must be lists')
    def ids(items, field):
        values = []
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get(field), str) or not item[field].strip() or item[field] in values:
                raise ValueError(f'invalid or duplicate {field}')
            values.append(item[field])
        return set(values)
    missing_ids, event_ids, shot_ids = ids(missing, 'missing_id'), ids(events, 'event_id'), ids(shots, 'shot_id')
    characters = {str(c['char_id']) for c in (take.get('characters') or [])
                  if isinstance(c, dict) and c.get('char_id')}
    objects = {str(o.get('object_id') or o.get('id')) for o in (take.get('objects') or [])
               if isinstance(o, dict) and (o.get('object_id') or o.get('id'))}
    participants = characters | objects
    pictures = identity_map(take.get('characters') or [], take.get('reference_bindings') or [])
    def audio_number(value):
        if isinstance(value, bool):
            return None
        if isinstance(value, int) and value > 0:
            return value
        match = re.fullmatch(r'\s*(?:<Audio\s+)?(\d+)>?\s*', str(value or ''), re.IGNORECASE)
        return int(match.group(1)) if match and int(match.group(1)) > 0 else None
    audio_refs = set()
    def collect_audio(value, audio_context=False):
        if isinstance(value, dict):
            context = audio_context or str(value.get('type') or value.get('kind') or value.get('category') or '').lower() in ('audio', 'voice', 'sound')
            for name, child in value.items():
                is_audio = 'audio' in name.lower()
                if (is_audio or (context and name in ('number', 'reference', 'reference_number'))) and (n := audio_number(child)):
                    audio_refs.add(n)
                if isinstance(child, (dict, list)):
                    collect_audio(child, context or is_audio)
        elif isinstance(value, list):
            for child in value:
                if audio_context and (n := audio_number(child)):
                    audio_refs.add(n)
                collect_audio(child, audio_context)
    collect_audio(take.get('reference_bindings') or [])
    collect_audio(take.get('audio_references') or [], True)
    collect_audio(take.get('speech_events') or [])
    collect_audio(take.get('take_state') or {})
    for event in events:
        if any(field not in event for field in ('speaker_id', 'addressee_id', 'audio_reference', 'lip_sync', 'gaze_events')):
            raise ValueError(f"{event['event_id']}: speech fields must be present (nullable where unknown)")
        start, end = number(event.get('start_s'), 'speech start'), number(event.get('end_s'), 'speech end')
        if not 0 <= start < end <= duration or not isinstance(event.get('text'), str):
            raise ValueError('invalid speech event')
        for field in ('speaker_id', 'addressee_id'):
            if event.get(field) is not None and event[field] not in characters:
                raise ValueError(f'unknown {field}')
        if not isinstance(event.get('gaze_events'), list):
            raise ValueError('gaze_events must be a list')
        if event.get('lip_sync') is not None and not isinstance(event['lip_sync'], bool):
            raise ValueError('lip_sync must be boolean or null')
        if event.get('audio_reference') is not None and audio_number(event['audio_reference']) not in audio_refs:
            raise ValueError(f"{event['event_id']}: audio_reference is not present in the Take Packet")
        for gaze in event['gaze_events']:
            if not isinstance(gaze, dict) or not start <= number(gaze.get('time_s'), 'gaze time') <= end:
                raise ValueError('invalid gaze event')
            if gaze.get('target_id') is not None and gaze['target_id'] not in participants:
                raise ValueError('unknown gaze target')
    authored_events = []
    def collect_speech(value):
        if isinstance(value, dict):
            for name, child in value.items():
                if name in ('speech_events', 'dialogue_events', 'dialogue') and isinstance(child, list):
                    authored_events.extend(e for e in child if isinstance(e, dict) and isinstance(e.get('text'), str))
                elif isinstance(child, (dict, list)):
                    collect_speech(child)
        elif isinstance(value, list):
            for child in value:
                collect_speech(child)
    collect_speech(take)
    if authored_events:
        authored = authored_events
        remaining = list(events)
        for original in authored:
            fields = ('text', 'speaker_id', 'addressee_id', 'start_s', 'end_s', 'audio_reference', 'lip_sync')
            matches = [e for e in remaining if all(e.get(f) == original[f] for f in fields if f in original)
                       and (not original.get('event_id') or e['event_id'] == original['event_id'])]
            if not matches:
                raise ValueError(f"authored speech {original.get('event_id') or original['text']!r} is missing or changed")
            remaining.remove(matches[0])
        if authored and remaining:
            raise ValueError('speech contains events absent from structured Take Packet')
    seen_keys, key_times, frames, last_end = set(), {}, set(), 0.0
    bindings, warnings = [], []
    for i, shot in enumerate(shots):
        sid = shot['shot_id']
        start, end = number(shot.get('start_s'), 'shot start'), number(shot.get('end_s'), 'shot end')
        if abs(start - last_end) > 1e-8 or not start < end <= duration or _frame(end) <= _frame(start):
            raise ValueError(f'{sid}: gap, overlap or invalid duration')
        if shot.get('transition_in') != ('START' if i == 0 else 'CUT'):
            raise ValueError(f'{sid}: invalid transition_in')
        for field in ('shot_size', 'composition', 'action'):
            if not isinstance(shot.get(field), str):
                raise ValueError(f'{sid}: {field} must be text')
        if not isinstance(shot.get('camera'), dict) or not isinstance(shot.get('visible_subjects'), list):
            raise ValueError(f'{sid}: camera and visible_subjects required')
        if 'primary_subject' not in shot or 'target_id' not in shot['camera']:
            raise ValueError(f'{sid}: primary_subject and camera target_id must be present')
        for field in ('angle', 'movement', 'description'):
            if not isinstance(shot['camera'].get(field), str):
                raise ValueError(f'{sid}: camera {field} must be text')
        for subject in shot['visible_subjects'] + ([shot['primary_subject']] if shot.get('primary_subject') else []):
            if subject not in participants:
                raise ValueError(f'{sid}: unknown subject {subject}')
        for field in ('continuity_start', 'continuity_end'):
            if not isinstance(shot.get(field), list):
                raise ValueError(f'{sid}: {field} must be a list')
        refs = shot.get('speech_event_ids')
        if not isinstance(refs, list) or any(x not in event_ids for x in refs):
            raise ValueError(f'{sid}: invalid speech event reference')
        for event in events:
            overlaps = event['start_s'] < end and event['end_s'] > start
            if overlaps != (event['event_id'] in refs):
                raise ValueError(f"{sid}: speech event {event['event_id']} must match its time interval")
        keys = shot.get('keyframes')
        if not isinstance(keys, list) or not keys:
            raise ValueError(f'{sid}: keyframes required')
        prev = -1
        for index, key in enumerate(keys):
            kid = key.get('key_id') if isinstance(key, dict) else None
            if not isinstance(kid, str) or not kid or kid in seen_keys:
                raise ValueError(f'{sid}: invalid or duplicate key_id')
            if any(str(key.get(field) or '').upper() == 'CUT' for field in ('transition', 'transition_in', 'transition_out')):
                raise ValueError(f'{kid}: cuts must start a new shot')
            seen_keys.add(kid)
            t = number(key.get('time_s'), f'{kid} time_s')
            key_times[kid] = t
            frame = _frame(t)
            if not start <= t < end or not _frame(start) <= frame < _frame(end) or t < prev or frame in frames or (index == 0 and frame != _frame(start)):
                raise ValueError(f'{kid}: invalid frame or time')
            frames.add(frame)
            prev = t
            code, missing_id = key.get('card_id'), key.get('missing_id')
            if bool(code) == bool(missing_id):
                raise ValueError(f'{kid}: specify exactly one card_id or missing_id')
            if missing_id and missing_id not in missing_ids:
                raise ValueError(f'{kid}: unknown missing_id')
            alternatives = key.get('alternative_cards')
            if not isinstance(alternatives, list):
                raise ValueError(f'{kid}: alternative_cards must be a list')
            for candidate in ([code] if code else []) + alternatives:
                if not isinstance(candidate, str):
                    raise ValueError(f'{kid}: invalid card code')
                if candidate not in cards:
                    raise ValueError(f'{kid}: unknown card code {candidate}')
                for subject in cards[candidate].get('subjects') or []:
                    if not isinstance(subject, dict):
                        continue
                    subject_id = subject.get('char_id')
                    pic = picture_number(subject.get('picture'))
                    if subject.get('identity_status') == 'CONFIRMED' and subject_id in pictures and pic and pic not in pictures[subject_id]:
                        raise ValueError(f'{kid}: {candidate} confirmed identity conflicts with Picture binding')
                bindings.append({'shot_id': sid, 'key_id': kid, 'time_s': t, 'card_id': candidate,
                                 'role': key.get('role'), 'alternative': candidate != code, 'card_uuid': cards[candidate].get('card_id'),
                                 'image_sha256': cards[candidate].get('image_sha256')})
            if code:
                subjects = cards[code].get('subjects') or []
                required = key.get('required_subjects', [])
                if not isinstance(required, list) or any(x not in participants for x in required):
                    raise ValueError(f'{kid}: invalid required_subjects')
                for subject_id in required:
                    matches = [s for s in subjects if isinstance(s, dict) and s.get('char_id') == subject_id]
                    unknown = any(isinstance(s, dict) and s.get('identity_status') in ('UNKNOWN', 'AMBIGUOUS') for s in subjects)
                    if not matches and subjects and not unknown and all(s.get('identity_status') == 'CONFIRMED' for s in subjects if isinstance(s, dict)):
                        raise ValueError(f'{kid}: required subject {subject_id} is absent from confirmed image subjects')
                    if not matches:
                        warnings.append(f'{kid}: identity of {subject_id} requires visual review')
                    elif any(s.get('identity_status') != 'CONFIRMED' for s in matches):
                        warnings.append(f'{kid}: identity of {subject_id} is not confirmed')
                    if matches and key.get('face_required') is True and all(s.get('face_visible') is False for s in matches):
                        raise ValueError(f'{kid}: required face is not visible')
                    if matches and key.get('face_required') is True and all(s.get('face_visible') is None for s in matches):
                        warnings.append(f'{kid}: face visibility of {subject_id} requires visual review')
                requirements = key.get('subject_requirements', [])
                if not isinstance(requirements, list):
                    raise ValueError(f'{kid}: subject_requirements must be a list')
                for requirement in requirements:
                    if not isinstance(requirement, dict) or requirement.get('subject_id') not in participants:
                        raise ValueError(f'{kid}: invalid subject requirement')
                    subject_id = requirement['subject_id']
                    matches = [s for s in subjects if isinstance(s, dict) and s.get('char_id') == subject_id]
                    for field in ('picture', 'face_visible', 'mouth_visible', 'body_orientation', 'head_orientation', 'gaze_direction', 'posture'):
                        if field not in requirement or requirement[field] is None or not matches:
                            continue
                        evidence = matches[0]
                        actual, expected = evidence.get(field), requirement[field]
                        if field == 'picture':
                            actual, expected = picture_number(actual), picture_number(expected)
                        certainty = (evidence.get('field_certainty') or {}).get(field) if isinstance(evidence.get('field_certainty'), dict) else None
                        confirmed = (field == 'picture' and evidence.get('identity_status') == 'CONFIRMED') or (field in ('face_visible', 'mouth_visible') and isinstance(actual, bool)) or certainty == 'CONFIRMED'
                        known = actual is not None and str(actual).strip().upper() not in ('UNKNOWN', 'AMBIGUOUS', 'UNCERTAIN', '')
                        if known and confirmed and actual != expected:
                            raise ValueError(f'{kid}: {subject_id} confirmed {field} conflicts with requirement')
                        if not known or not confirmed:
                            warnings.append(f'{kid}: {subject_id} {field} requires visual review')
            if key.get('role') not in ('START', 'ACTION', 'END') or key.get('priority') not in ('MANDATORY', 'OPTIONAL'):
                raise ValueError(f'{kid}: invalid role or priority')
            if not isinstance(key.get('state'), str) or not isinstance(key.get('selection_reason'), str):
                raise ValueError(f'{kid}: state and selection_reason required')
        segments = shot.get('motion_segments')
        if not isinstance(segments, list) or len(segments) != len(keys) - 1:
            raise ValueError(f'{sid}: motion segment count must equal keyframe count minus one')
        for segment, a, b in zip(segments, keys, keys[1:]):
            if not isinstance(segment, dict) or segment.get('from_key') != a['key_id'] or segment.get('to_key') != b['key_id'] or not isinstance(segment.get('subject_motion'), str) or not isinstance(segment.get('camera_motion'), str) or not isinstance(segment.get('continuity_risks'), list):
                raise ValueError(f'{sid}: invalid motion segment')
            if any(str(segment.get(field) or '').upper() == 'CUT' for field in ('transition', 'transition_in', 'transition_out')):
                raise ValueError(f'{sid}: cuts must start a new shot')
        if not isinstance(shot.get('tail_action'), str):
            raise ValueError(f'{sid}: tail_action required')
        last_end = end
    if abs(last_end - duration) > 1e-8:
        raise ValueError('last shot must end at authored duration')
    shots_by_id = {shot['shot_id']: shot for shot in shots}
    for item in missing:
        if item.get('shot_id') not in shot_ids or item.get('priority') not in ('MANDATORY', 'OPTIONAL'):
            raise ValueError('invalid missing keyframe')
        missing_time = number(item.get('time_s'), 'missing time_s')
        parent_shot = shots_by_id[item['shot_id']]
        if not parent_shot['start_s'] <= missing_time < parent_shot['end_s']:
            raise ValueError('missing keyframe outside take')
        required_subjects = item.get('required_subjects', [])
        if not isinstance(required_subjects, list) or any(subject not in participants for subject in required_subjects):
            raise ValueError('missing keyframe has invalid required_subjects')
        for field in ('reason', 'image_generation_prompt'):
            if not isinstance(item.get(field), str):
                raise ValueError(f'missing keyframe {field} must be text')
        for field in ('previous_key', 'next_key'):
            if item.get(field) is not None and item[field] not in seen_keys:
                raise ValueError(f'missing keyframe has unknown {field}')
        if item.get('previous_key') is not None and key_times[item['previous_key']] > missing_time:
            raise ValueError('missing keyframe precedes previous_key')
        if item.get('next_key') is not None and key_times[item['next_key']] < missing_time:
            raise ValueError('missing keyframe follows next_key')
    missing_by_id = {item['missing_id']: item for item in missing}
    for shot in shots:
        for key in shot['keyframes']:
            if key.get('missing_id'):
                item = missing_by_id[key['missing_id']]
                if item['shot_id'] != shot['shot_id'] or _frame(item['time_s']) != _frame(key['time_s']):
                    raise ValueError(f"{key['key_id']}: missing image does not match shot and time")
                if item['priority'] != key['priority']:
                    raise ValueError(f"{key['key_id']}: missing image priority does not match keyframe")
    mandatory = any(item.get('priority') == 'MANDATORY' for item in missing)
    if mandatory != (plan['status'] == 'MISSING_REQUIRED_IMAGES'):
        raise ValueError('status does not match missing mandatory images')
    validated = copy.deepcopy(plan)
    for warning in warnings:
        if warning not in validated['coverage_warnings']:
            validated['coverage_warnings'].append(warning)
    return validated, bindings
