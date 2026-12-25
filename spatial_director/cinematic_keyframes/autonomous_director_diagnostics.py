"""Human-readable presentation of a director plan."""


def render(plan, catalog, *, cache_hit, requests, elapsed, path, warnings=(), usage=None):
    lines = ['AUTONOMOUS — STAGE 2B', f"Take: {plan.get('take_id')}",
             f"Duration: {plan.get('duration_s'):.2f} s", 'FPS: 24',
             f"Gallery: {len(catalog.get('cards', []))} images", f'Director cache: {"HIT" if cache_hit else "MISS"}',
             f'Director requests: {requests}', f'Time: {elapsed:.1f} s']
    if usage:
        lines.append(f'Token usage: {usage}')
    for shot in plan.get('shots', []):
        lines += ['', f"{shot['shot_id']} | {shot['start_s']:.2f}–{shot['end_s']:.2f} s | {shot['transition_in']}",
                  f"Composition: {shot.get('shot_size', '')} | {shot.get('composition', '')}",
                  f"Camera: {shot['camera'].get('movement', '')} | {shot['camera'].get('description', '')}",
                  f"Action: {shot.get('action', '')}"]
        for key in shot['keyframes']:
            lines.append(f"{key['time_s']:.2f} s | {key.get('card_id') or key.get('missing_id')} | {key.get('role')} | {key.get('selection_reason', '')}")
            if key.get('alternative_cards'):
                lines.append('Alternatives: ' + ', '.join(key['alternative_cards']))
        for segment in shot['motion_segments']:
            lines.append(f"Movement {segment['from_key']} → {segment['to_key']}: {segment['subject_motion']} | {segment['camera_motion']}")
            lines.extend('Continuity warning: ' + str(w) for w in segment['continuity_risks'])
        if shot.get('tail_action'):
            lines.append('Tail action: ' + shot['tail_action'])
        for event in plan.get('speech_events', []):
            if event['event_id'] in shot['speech_event_ids']:
                lines.append(f"Speech {event['start_s']:.2f}–{event['end_s']:.2f}: {event.get('speaker_id')} → {event.get('addressee_id')}: {event['text']}")
    for item in plan.get('missing_keyframes', []):
        lines.append(f"Missing {item.get('missing_id')}: {item.get('reason', '')} | {item.get('image_generation_prompt', '')}")
    lines.extend('Warning: ' + str(w) for w in [*warnings, *plan.get('coverage_warnings', []), *plan.get('continuity_warnings', [])])
    lines += ['', f"TOTAL SHOTS: {len(plan['shots'])}", f"TOTAL KEYFRAMES: {sum(len(s['keyframes']) for s in plan['shots'])}",
              f"TOTAL CUTS: {len(plan['shots'])-1}", f"STATUS: {plan['status']}", f'JSON: {path}']
    lines.insert(-2, f"MISSING REQUIRED IMAGES: {sum(item.get('priority') == 'MANDATORY' for item in plan.get('missing_keyframes', []))}")
    return '\n'.join(lines)
